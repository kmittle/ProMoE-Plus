import contextlib
import torch
import torch.nn as nn
import numpy as np
import math
import threading
import os
from functools import partial
import torch.nn.functional as F
from itertools import repeat
import collections.abc

from .triton_dit_kernels import _apply_adaln, can_fuse_adaln

try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode
except Exception:  # pragma: no cover
    _get_current_dispatch_mode = None

_ARE_FUNCTORCH_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_IS_TORCH_FUNCTION_MODE_ENABLED = getattr(torch._C, "_is_torch_function_mode_enabled", None)

_TIMESTEP_FREQ_CACHE_LOCK = threading.Lock()
_TIMESTEP_FREQ_CACHE: dict[tuple[int, float, torch.device], torch.Tensor] = {}

# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse

to_2tuple = _ntuple(2)

class Mlp(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            use_conv=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)
        linear_layer = partial(nn.Conv2d, kernel_size=1) if use_conv else nn.Linear

        self.fc1 = linear_layer(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = linear_layer(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        x = linear_tanh_gelu(self.fc1, self.act, x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class MoeMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size)
        self.act_fn = nn.GELU(approximate='tanh')

    def forward(self, x):
        return self.down_proj(linear_tanh_gelu(self.up_proj, self.act_fn, x))


class MoeMLP_DiffMoE(nn.Module):
    def __init__(self, hidden_size, intermediate_size, pretraining_tp=2):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()
        self.pretraining_tp = pretraining_tp

    def forward(self, x):
        if self.pretraining_tp > 1:
            slice = self.intermediate_size // self.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0) 
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.pretraining_tp)], dim=-1
            )
            up_proj = torch.cat([F.linear(x, up_proj_slices[i]) for i in range(self.pretraining_tp)], dim=-1)

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=-1)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


class Attention(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            head_dim = None,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        if head_dim is None:
            assert dim % num_heads == 0, 'dim should be divisible by num_heads'
            self.head_dim = dim // num_heads
        else:
            self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.fused_attn = True

        self.qkv = nn.Linear(dim, self.head_dim * self.num_heads * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.head_dim * self.num_heads, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def has_forward_hooks(module):
    return bool(
        module._forward_hooks or module._forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
    )


def has_module_hooks(module):
    return bool(
        has_forward_hooks(module) or module._backward_hooks or module._backward_pre_hooks
        or nn.modules.module._global_backward_hooks or nn.modules.module._global_backward_pre_hooks
    )


def _consumer_has_input_hooks(module):
    if has_module_hooks(module):
        return True
    if type(module) is nn.Linear:
        return False
    if type(module) is Attention:
        return has_module_hooks(module.qkv)
    if type(module) is Mlp:
        return has_module_hooks(module.fc1)
    if type(module) is MoeMLP:
        return has_module_hooks(module.up_proj)
    return any(has_module_hooks(child) for child in module.modules())


def adaln_modulate(norm, x, shift, scale, *, linear_consumer=None, also_bf16=False):
    if (
        not can_fuse_adaln(x, shift, scale)
        or type(norm) is not nn.LayerNorm or norm.elementwise_affine
        or norm.normalized_shape != (x.shape[-1],)
        or "forward" in norm.__dict__
        or has_forward_hooks(norm)
        or norm._backward_hooks or norm._backward_pre_hooks
        or nn.modules.module._global_backward_hooks or nn.modules.module._global_backward_pre_hooks
    ):
        result = modulate(norm(x), shift, scale)
        return (result, result.to(torch.bfloat16)) if also_bf16 else result
    if linear_consumer is not None and _consumer_has_input_hooks(linear_consumer):
        result = modulate(norm(x), shift, scale)
        return (result, result.to(torch.bfloat16)) if also_bf16 else result
    out_dtype = x.dtype
    if (
        linear_consumer is not None
        and x.is_cuda and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        out_dtype = torch.bfloat16
    return _apply_adaln(x, shift, scale, norm.eps, out_dtype, also_bf16)


class _SharedSiluValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, value):
        ctx.save_for_backward(c)
        return value

    @staticmethod
    def backward(ctx, grad):
        (c,) = ctx.saved_tensors
        # Keep the separate SiLU backward for each consumer and its original
        # rounding before contributions to c are added.
        return torch.ops.aten.silu_backward(grad, c), None


def precompute_modulation_silu(c):
    if (
        type(c) is not torch.Tensor or not c.is_cuda or torch.jit.is_tracing()
        or c.is_inference()
        or torch.autograd.forward_ad._current_level >= 0
        or (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and _ARE_FUNCTORCH_TRANSFORMS_ACTIVE())
        or (_IS_FUNCTIONAL_TENSOR is not None and _IS_FUNCTIONAL_TENSOR(c))
        or (_get_current_dispatch_mode is not None and _get_current_dispatch_mode() is not None)
        or (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and _IS_TORCH_FUNCTION_MODE_ENABLED())
    ):
        return None
    return F.silu(c.detach()), c._version


def modulation_from_condition(module, c, c_silu):
    if (
        c_silu is not None and type(module) is nn.Sequential and len(module) == 2
        and type(module[0]) is nn.SiLU and not module[0].inplace
        and type(module[1]) is nn.Linear
        and not any(has_module_hooks(part) for part in (module, module[0], module[1]))
        and "forward" not in module.__dict__ and "forward" not in module[0].__dict__
        and "forward" not in module[1].__dict__
        and not c.is_inference() and c_silu[1] == c._version
    ):
        value = _SharedSiluValue.apply(c, c_silu[0]) if torch.is_grad_enabled() and c.requires_grad else c_silu[0]
        return module[1](value)
    return module(c)


_ADDMM_GELU_LOCK = threading.Lock()
_ADDMM_GELU_SUPPORT = {}
_ADDMM_GELU_LOCAL = threading.local()


@contextlib.contextmanager
def cache_linear_gelu_weights():
    previous = getattr(_ADDMM_GELU_LOCAL, "weights", None)
    if previous is not None:
        yield
        return
    _ADDMM_GELU_LOCAL.weights = {}
    try:
        yield
    finally:
        _ADDMM_GELU_LOCAL.weights = None


def _linear_gelu_parameters(linear, dtype):
    bias, weight = linear.bias, linear.weight
    cache = getattr(_ADDMM_GELU_LOCAL, "weights", None)
    if cache is None or weight.is_inference() or bias.is_inference():
        return bias.to(dtype), weight.to(dtype).T
    stream = torch.cuda.current_stream(weight.device).cuda_stream if weight.is_cuda else None
    key = linear, dtype, stream
    version = tuple((t._version, t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in (bias, weight))
    entry = cache.get(key)
    if entry is None or entry[0] is not bias or entry[1] is not weight or entry[2] != version:
        entry = cache[key] = (bias, weight, version, bias.to(dtype), weight.to(dtype).T)
    return entry[3], entry[4]


def _check_addmm_tanh_gelu(device, dtype):
    key = (device, dtype)
    with _ADDMM_GELU_LOCK:
        if key not in _ADDMM_GELU_SUPPORT:
            try:
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    # Identity weights and multiples of 1/32 make the biased
                    # accumulator exact in both low-precision dtypes.
                    pre = (torch.arange(256, device=device).view(16, 16) % 161 - 80).to(dtype) / 32
                    bias = torch.arange(1, 17, device=device).to(dtype) / 32
                    x = pre - bias
                    weight = torch.eye(16, device=device, dtype=dtype)
                    actual = torch.ops.aten._addmm_activation(bias, x, weight.T, use_gelu=True)
                    ref_tanh = F.gelu(pre, approximate="tanh")
                    ref_erf = F.gelu(pre, approximate="none")
                    lower = torch.nextafter(ref_tanh, torch.full_like(ref_tanh, -torch.inf))
                    upper = torch.nextafter(ref_tanh, torch.full_like(ref_tanh, torch.inf))
                    within_one_ulp = ((lower <= actual) & (actual <= upper)).all()
                    actual_f32 = actual.float()
                    tanh_error = (actual_f32 - ref_tanh.float()).abs().max()
                    erf_error = (actual_f32 - ref_erf.float()).abs().max()
                    supported = bool(within_one_ulp & (tanh_error < erf_error))
            except (RuntimeError, NotImplementedError, AttributeError):
                supported = False
            _ADDMM_GELU_SUPPORT[key] = supported
        return _ADDMM_GELU_SUPPORT[key]


def linear_tanh_gelu(linear, activation, x):
    if (
        x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.bfloat16, torch.float16)
        and type(x) is torch.Tensor and type(linear) is nn.Linear and type(activation) is nn.GELU
        and x.numel() > 0 and activation.approximate == "tanh" and linear.bias is not None
        and (
            linear.weight.dtype == linear.bias.dtype == x.dtype
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == x.dtype)
        )
        and not has_module_hooks(linear) and not has_module_hooks(activation)
        and "forward" not in linear.__dict__ and "forward" not in activation.__dict__
        and os.environ.get("PROMOE_FUSED_ADDMM_GELU", "1").strip() != "0"
        and torch.autograd.forward_ad._current_level < 0
        and not torch.jit.is_tracing()
        and not (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and _ARE_FUNCTORCH_TRANSFORMS_ACTIVE())
        and not (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and _IS_TORCH_FUNCTION_MODE_ENABLED())
        and (_get_current_dispatch_mode is None or _get_current_dispatch_mode() is None)
        and not (_IS_FUNCTIONAL_TENSOR is not None and _IS_FUNCTIONAL_TENSOR(x))
        and _check_addmm_tanh_gelu(x.device, x.dtype)
    ):
        with torch.autocast("cuda", enabled=False):
            bias, weight_t = _linear_gelu_parameters(linear, x.dtype)
            out = torch.ops.aten._addmm_activation(
                bias, x.reshape(-1, x.shape[-1]), weight_t,
                use_gelu=True,
            )
        return out.reshape(*x.shape[:-1], linear.out_features)
    return activation(linear(x))


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        device = t.device
        # Short-circuit compiler/JIT checks before runtime dispatch/functorch probes so
        # torch.compile(fullgraph=True), torch.export, and torch.jit.trace stay graph-break-free.
        can_cache = (
            device.type != "meta"
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and not torch.jit.is_tracing()
            and type(t) is torch.Tensor
            and (_get_current_dispatch_mode is None or _get_current_dispatch_mode() is None)
            and not (_IS_TORCH_FUNCTION_MODE_ENABLED is not None and bool(_IS_TORCH_FUNCTION_MODE_ENABLED()))
            and not (_ARE_FUNCTORCH_TRANSFORMS_ACTIVE is not None and bool(_ARE_FUNCTORCH_TRANSFORMS_ACTIVE()))
            and not (_IS_FUNCTIONAL_TENSOR is not None and bool(_IS_FUNCTIONAL_TENSOR(t)))
        )
        if not can_cache:
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
            ).to(device=device)
        else:
            cache_key = (int(dim), float(max_period), device)
            with _TIMESTEP_FREQ_CACHE_LOCK:
                freqs = _TIMESTEP_FREQ_CACHE.get(cache_key)
            if freqs is None:
                with torch.inference_mode(False), torch.no_grad():
                    freqs = torch.exp(
                        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
                    ).to(device=device)
                is_plain_tensor = (
                    type(freqs) is torch.Tensor
                    and not (_IS_FUNCTIONAL_TENSOR is not None and bool(_IS_FUNCTIONAL_TENSOR(freqs)))
                )
                if is_plain_tensor:
                    if device.type == "cuda":
                        # One-time sync on cold CUDA publication so other streams
                        # never observe an in-flight frequency tensor.
                        torch.cuda.current_stream(device).synchronize()
                    with _TIMESTEP_FREQ_CACHE_LOCK:
                        freqs = _TIMESTEP_FREQ_CACHE.setdefault(cache_key, freqs)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob, return_labels=False):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        self.return_labels = return_labels

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        if self.return_labels:
            return embeddings, labels
        else:
            return embeddings



#################################################################################
#                                 Core DiT Layer                                #
#################################################################################


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = adaln_modulate(self.norm_final, x, shift, scale, linear_consumer=self.linear)
        x = self.linear(x)
        return x


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


class PrototypeMLP(nn.Module):
    """
    Timestep-conditioned prototype transformer for proto_t variants.

    Given the static cluster_centers (E, D_proto) and a per-sample timestep
    embedding (B, D_t), produce per-sample prototypes (B, E, D_out) that live in
    the same feature space as the tokens at that timestep — so that routing
    similarity can be computed within the same noise level on both sides.

    Inputs are LayerNorm'd per-source (prototype, timestep) BEFORE concatenation so
    both enter the MLP at comparable scale (cluster_centers ~0.02 vs t_emb ~O(1)).
    Topology: LN(cc) || LN(t) -> Linear(D_proto + D_t -> D_inter) -> GELU
              -> Linear(D_inter -> D_out), with D_inter = 2 * D_out (2x expansion).
              The skip path uses RAW (un-normed) cc, so step-0 == base ProMoE still holds.

    Two update modes:
      - "residual":   prototype_t = cluster_centers + MLP(concat(cc, t_emb))
                      fc2 is zero-initialized so at step 0 the MLP delta is 0
                      and prototype_t == cluster_centers exactly (matches base
                      ProMoE step 0 behavior bit-identical).
      - "direct":     prototype_t = proto_proj(cc) + MLP(concat(cc, t_emb))
                      proto_proj is a trainable Linear(D_proto -> D_out)
                      initialized as the identity matrix; fc2 still zero-init.
                      Step 0 -> I @ cc + 0 == cc. Adds D_proto * D_out params
                      per block compared to residual mode.
    """

    def __init__(self, prototype_dim, time_dim, output_dim, intermediate_dim=None,
                 update_mode="residual"):
        super().__init__()
        if update_mode not in ("residual", "direct"):
            raise ValueError(
                f"PrototypeMLP update_mode must be 'residual' or 'direct', "
                f"got {update_mode!r}"
            )
        if intermediate_dim is None:
            intermediate_dim = 2 * output_dim
        if update_mode == "direct" and prototype_dim != output_dim:
            raise ValueError(
                f"direct mode identity-init requires prototype_dim == output_dim, "
                f"got prototype_dim={prototype_dim}, output_dim={output_dim}"
            )

        self.prototype_dim = prototype_dim
        self.time_dim = time_dim
        self.output_dim = output_dim
        self.update_mode = update_mode

        # Per-input LayerNorm applied BEFORE concatenation, so the prototype and the
        # timestep embedding enter the MLP at comparable scale (cluster_centers ~0.02
        # vs t_emb ~O(1)). Applied on the MLP-input path ONLY; the skip path keeps raw cc.
        self.proto_norm = nn.LayerNorm(prototype_dim)
        self.time_norm = nn.LayerNorm(time_dim)

        # MLP delta path (same for both modes)
        self.fc1 = nn.Linear(prototype_dim + time_dim, intermediate_dim, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(intermediate_dim, output_dim, bias=True)

        # Direct mode: trainable identity-init projection on the cc skip path.
        if update_mode == "direct":
            self.proto_proj = nn.Linear(prototype_dim, output_dim, bias=False)
        else:
            self.proto_proj = None

        self._init_weights()

    def _init_weights(self):
        # fc1: default Kaiming uniform (PyTorch Linear default).
        # fc2: zero-init so the delta path contributes 0 at step 0.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        # proto_proj: identity-init (direct mode only).
        if self.proto_proj is not None:
            nn.init.eye_(self.proto_proj.weight)

    def forward(self, cluster_centers, t_emb):
        """
        Args:
            cluster_centers: (E, D_proto)
            t_emb:           (B, D_t)
        Returns:
            prototype_t:     (B, E, D_out)
        """
        B = t_emb.shape[0]
        E = cluster_centers.shape[0]
        # MLP-input path: LayerNorm each input BEFORE concat so the prototype (~0.02)
        # and the timestep embedding (~O(1)) enter fc1 at comparable scale.
        cc_norm = self.proto_norm(cluster_centers)              # (E, D_proto)
        t_norm = self.time_norm(t_emb)                          # (B, D_t)
        cc_norm_exp = cc_norm.unsqueeze(0).expand(B, E, -1)     # (B, E, D_proto)
        t_norm_exp = t_norm.unsqueeze(1).expand(B, E, -1)       # (B, E, D_t)
        combined = torch.cat([cc_norm_exp, t_norm_exp], dim=-1)  # (B, E, D_proto + D_t)

        delta = self.fc2(self.act(self.fc1(combined)))           # (B, E, D_out)

        # Skip/residual path uses RAW (un-normed) cluster_centers — preserves the
        # prototype identity and the step-0 == base-ProMoE invariant (delta == 0 at init,
        # so prototype_t == cc regardless of the input LayerNorm).
        cc_exp = cluster_centers.unsqueeze(0).expand(B, E, -1)   # (B, E, D_proto)
        if self.update_mode == "residual":
            return cc_exp + delta
        else:  # direct
            return self.proto_proj(cc_exp) + delta

