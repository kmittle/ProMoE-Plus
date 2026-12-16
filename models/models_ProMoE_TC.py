from contextvars import ContextVar
from dataclasses import dataclass
import os
import threading
import weakref

import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed
import torch.nn.functional as F
from .auxiliary_loss import AddAuxiliaryLoss, suppress_auxiliary_loss_backward
from .moe_grouped_gemm import can_use_grouped_gemm, grouped_moe_mlp_forward, is_moe_grouped_gemm_enabled
from .modules import (
    Attention, FinalLayer, LabelEmbedder, Mlp, MoeMLP, TimestepEmbedder, adaln_modulate,
    get_2d_sincos_pos_embed, has_forward_hooks, has_module_hooks, modulation_from_condition, precompute_modulation_silu,
)
from .triton_dit_kernels import fused_gated_residual_add
from .triton_dit_kernels import _usable as _can_use_triton_ops
from .triton_grouped_gemm import is_triton_available
from .triton_router_ops import segmented_cluster_means
from .phase_metric import PhaseConditionedRoutingMetric


_THREAD_MOE_STATE = threading.local()
_THREAD_DIT_PARTITION = threading.local()
# Per-forward block slots, installed only around the sampler's final conditional prediction.
_SAMPLE_LOAD_SLOTS = ContextVar("sample_load_slots", default=None)


def _record_sample_indices(block, flat_indices):
    """Fallback for eval dispatchers without grouped GEMM offsets."""
    slots = _SAMPLE_LOAD_SLOTS.get()
    if slots is not None and block in slots:
        slots[block].add_indices(flat_indices.reshape(-1))


@dataclass
class _RoutingInputs:
    hidden: torch.Tensor
    hidden_version: int | None
    labels: torch.Tensor | None
    label_version: int | None
    center_version: int | None
    tokens: torch.Tensor
    unit: torch.Tensor
    centers: torch.Tensor
    scores: torch.Tensor
    indices: torch.Tensor | None = None
    weights: torch.Tensor | None = None


def _dit_partition_map() -> weakref.WeakKeyDictionary:
    """Per-thread prebuilt ``LabelPartition`` override map keyed by DiT instance."""
    mapping = getattr(_THREAD_DIT_PARTITION, "partitions", None)
    if mapping is None:
        mapping = weakref.WeakKeyDictionary()
        _THREAD_DIT_PARTITION.partitions = mapping
    return mapping


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Return ``tensor._version`` for normal tensors, or ``None`` for inference tensors."""
    if tensor.is_inference():
        return None
    return int(tensor._version)


def _select_batch(
    tensor: torch.Tensor,
    index: torch.Tensor,
    *,
    expected_batch_size: int | None = None,
) -> torch.Tensor:
    """Zero-sync integer dim-0 gather preserving non-contiguous (e.g. channels_last) layout."""
    if expected_batch_size is not None and (
        tensor.dim() == 0 or int(tensor.shape[0]) != int(expected_batch_size)
    ):
        raise IndexError(
            f"The shape of the mask [{expected_batch_size}] at index 0 does not match "
            f"the shape of the indexed tensor {list(tensor.shape)} at index 0"
        )
    if tensor.is_contiguous():
        return tensor.index_select(0, index)
    return tensor[index]


def _select_all_batch(
    tensor: torch.Tensor,
    index: torch.Tensor,
    *,
    expected_batch_size: int | None = None,
    clone_if_contiguous: bool = False,
) -> torch.Tensor:
    """Zero-sync all-row gather matching ``tensor[all_true_mask]`` strides on non-contiguous inputs."""
    if expected_batch_size is not None and (
        tensor.dim() == 0 or int(tensor.shape[0]) != int(expected_batch_size)
    ):
        raise IndexError(
            f"The shape of the mask [{expected_batch_size}] at index 0 does not match "
            f"the shape of the indexed tensor {list(tensor.shape)} at index 0"
        )
    if tensor.is_contiguous() and (
        tensor.dim() == 0
        or int(tensor.shape[0]) != 1
        or int(tensor.stride(0)) == int(tensor.numel())
    ):
        return tensor.clone() if clone_if_contiguous else tensor
    return tensor[index]


def _moe_runtime_state(block: nn.Module) -> dict:
    """Per-thread transient forward state for a MoE block (deepcopy- & thread-safe)."""
    states = getattr(_THREAD_MOE_STATE, "states", None)
    if states is None:
        states = weakref.WeakKeyDictionary()
        _THREAD_MOE_STATE.states = states
    state = states.get(block)
    if state is None:
        state = {
            "label_partition": None,
            "skip_contrastive_loss": False,
            "zero_sync_contrastive": False,
            "corr_context": None,
            "corr_record": False,
            "corr_delta": None,
        }
        states[block] = state
    return state


@dataclass(frozen=True)
class LabelPartition:
    """Cached per-pass image-level conditional/unconditional split of ``labels``.

    Built once at the top of a DiT forward pass (1 tiny D2H read of ``B`` bools)
    and shared across all MoE blocks in that pass, eliminating per-block
    ``.any()`` / ``torch.where`` / boolean-indexing GPU-CPU synchronizations
    while preserving exact conditional token order and matmul shapes.
    """

    labels: torch.Tensor
    labels_version: int | None
    batch_size: int
    cond_image_idx: torch.Tensor
    uncond_image_idx: torch.Tensor
    all_cond: bool
    has_cond: bool
    has_uncond: bool
    uncond_label: int = 1000
    prefix_limit: int | None = None
    prefix_cond_count: int = 0


def build_label_partition_from_tensors(
    labels: torch.Tensor,
    *,
    cond_image_idx: torch.Tensor,
    uncond_image_idx: torch.Tensor,
    all_cond: bool,
    has_cond: bool,
    has_uncond: bool,
    uncond_label: int = 1000,
    prefix_limit: int | None = None,
    prefix_cond_count: int = 0,
    expected_batch_size: int | None = None,
) -> LabelPartition:
    """Build a ``LabelPartition`` from already-on-device index tensors (zero D2H/H2D copy)."""
    flat = labels.reshape(-1)
    batch_size = int(flat.shape[0])
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise RuntimeError(
            f"labels shape {tuple(labels.shape)} is invalid for batch_size={expected_batch_size}"
        )
    if int(cond_image_idx.numel()) + int(uncond_image_idx.numel()) != batch_size:
        raise RuntimeError(
            f"label partition counts ({int(cond_image_idx.numel())} + {int(uncond_image_idx.numel())}) "
            f"do not match batch_size={batch_size}"
        )
    return LabelPartition(
        labels=labels,
        labels_version=_tensor_version(labels),
        batch_size=batch_size,
        cond_image_idx=cond_image_idx,
        uncond_image_idx=uncond_image_idx,
        all_cond=bool(all_cond),
        has_cond=bool(has_cond),
        has_uncond=bool(has_uncond),
        uncond_label=uncond_label,
        prefix_limit=prefix_limit,
        prefix_cond_count=int(prefix_cond_count),
    )


def build_contiguous_split_label_partition(
    labels: torch.Tensor,
    *,
    cond_count: int,
    uncond_count: int,
    uncond_label: int = 1000,
    prefix_limit: int | None = None,
    expected_batch_size: int | None = None,
) -> LabelPartition:
    """Zero-copy GPU ``LabelPartition`` for ``[0..cond_count)`` cond and ``[cond_count..B)`` uncond."""
    flat = labels.reshape(-1)
    batch_size = int(flat.shape[0])
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise RuntimeError(
            f"labels shape {tuple(labels.shape)} is invalid for batch_size={expected_batch_size}"
        )
    cond_count = int(cond_count)
    uncond_count = int(uncond_count)
    if cond_count < 0 or uncond_count < 0 or cond_count + uncond_count != batch_size:
        raise RuntimeError(
            f"label partition counts ({cond_count} + {uncond_count}) do not match batch_size={batch_size}"
        )
    device = labels.device
    all_cond = uncond_count == 0
    has_cond = cond_count > 0
    has_uncond = uncond_count > 0
    cond_image_idx = torch.arange(cond_count, device=device, dtype=torch.long)
    uncond_image_idx = (
        cond_image_idx.new_empty(0)
        if not has_uncond
        else torch.arange(cond_count, batch_size, device=device, dtype=torch.long)
    )
    prefix_cond_count = (
        0 if prefix_limit is None else max(0, min(int(prefix_limit), cond_count))
    )
    return LabelPartition(
        labels=labels,
        labels_version=_tensor_version(labels),
        batch_size=batch_size,
        cond_image_idx=cond_image_idx,
        uncond_image_idx=uncond_image_idx,
        all_cond=all_cond,
        has_cond=has_cond,
        has_uncond=has_uncond,
        uncond_label=uncond_label,
        prefix_limit=prefix_limit,
        prefix_cond_count=prefix_cond_count,
    )


def build_label_partition_from_lists(
    labels: torch.Tensor,
    *,
    cond_ids: list[int] | tuple[int, ...],
    uncond_ids: list[int] | tuple[int, ...],
    uncond_label: int = 1000,
    prefix_limit: int | None = None,
    expected_batch_size: int | None = None,
) -> LabelPartition:
    """Build a ``LabelPartition`` from already-known CPU index lists using at most one H2D copy."""
    flat = labels.reshape(-1)
    batch_size = int(flat.shape[0])
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise RuntimeError(
            f"labels shape {tuple(labels.shape)} is invalid for batch_size={expected_batch_size}"
        )
    cond_tuple = tuple(cond_ids)
    uncond_tuple = tuple(uncond_ids)
    if len(cond_tuple) + len(uncond_tuple) != batch_size:
        raise RuntimeError(
            f"label partition counts ({len(cond_tuple)} + {len(uncond_tuple)}) do not match batch_size={batch_size}"
        )
    device = labels.device
    all_cond = len(uncond_tuple) == 0
    has_cond = len(cond_tuple) > 0
    has_uncond = len(uncond_tuple) > 0
    if prefix_limit is None:
        prefix_cond_count = 0
    else:
        prefix_cond_count = sum(1 for idx in cond_tuple if idx < prefix_limit)
    if all_cond:
        cond_image_idx = torch.arange(batch_size, device=device, dtype=torch.long)
        uncond_image_idx = cond_image_idx.new_empty(0)
    elif not has_cond:
        cond_image_idx = torch.empty(0, device=device, dtype=torch.long)
        uncond_image_idx = torch.arange(batch_size, device=device, dtype=torch.long)
    else:
        packed = torch.tensor(cond_tuple + uncond_tuple, device=device, dtype=torch.long)
        n_cond = len(cond_tuple)
        cond_image_idx = packed[:n_cond]
        uncond_image_idx = packed[n_cond:]
    return LabelPartition(
        labels=labels,
        labels_version=_tensor_version(labels),
        batch_size=batch_size,
        cond_image_idx=cond_image_idx,
        uncond_image_idx=uncond_image_idx,
        all_cond=all_cond,
        has_cond=has_cond,
        has_uncond=has_uncond,
        uncond_label=uncond_label,
        prefix_limit=prefix_limit,
        prefix_cond_count=prefix_cond_count,
    )


def build_all_cond_label_partition(
    labels: torch.Tensor,
    *,
    uncond_label: int = 1000,
    prefix_limit: int | None = None,
    expected_batch_size: int | None = None,
) -> LabelPartition:
    """Zero-sync ``LabelPartition`` when the caller guarantees every label is conditional."""
    flat = labels.reshape(-1)
    batch_size = int(flat.shape[0])
    return build_contiguous_split_label_partition(
        labels,
        cond_count=batch_size,
        uncond_count=0,
        uncond_label=uncond_label,
        prefix_limit=prefix_limit,
        expected_batch_size=expected_batch_size,
    )


def build_label_partition(
    labels: torch.Tensor,
    *,
    uncond_label: int = 1000,
    prefix_limit: int | None = None,
    expected_batch_size: int | None = None,
) -> LabelPartition:
    """Partition 1D image-level ``labels`` into conditional and unconditional indices."""
    flat = labels.reshape(-1)
    batch_size = int(flat.shape[0])
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise RuntimeError(
            f"labels shape {tuple(labels.shape)} is invalid for batch_size={expected_batch_size}"
        )
    uncond_flags = (flat == uncond_label).tolist()
    cond_ids = [idx for idx, is_uncond in enumerate(uncond_flags) if not is_uncond]
    uncond_ids = [idx for idx, is_uncond in enumerate(uncond_flags) if is_uncond]
    return build_label_partition_from_lists(
        labels,
        cond_ids=cond_ids,
        uncond_ids=uncond_ids,
        uncond_label=uncond_label,
        prefix_limit=prefix_limit,
        expected_batch_size=expected_batch_size,
    )


#################################################################################
#                                ProMoE Layer                                  #
#################################################################################
class SparseMoeBlock(nn.Module):
    def __init__(
        self, 
        num_routed_experts, 
        hidden_size, 
        moe_intermediate_size, 
        shared_expert_intermediate_size,
        top_k=2,
        load_balance_loss_coef=0,
        norm_topk_prob=False,
        seq_aux=False,
        use_shared_expert=True,
        use_uncond_expert=True,
        router_weight_mode="softmax",
        routing_contrastive_lam=0,
        use_top_k_for_routing_contrastive=False,
        routing_contrastive_temperature=0.1,
        phase_metric_config=None,
        **kwargs,
    ):
        super().__init__()
        if use_uncond_expert:
            self.num_experts = num_routed_experts + 1
        else:
            self.num_experts = num_routed_experts
        self.num_routed_experts = num_routed_experts
        self.seq_aux = seq_aux
        self.hidden_size = hidden_size
        self.top_k = top_k

        self.cluster_centers = nn.Parameter(torch.randn(num_routed_experts, hidden_size))
        
        self.alpha = load_balance_loss_coef
        self.use_shared_expert = use_shared_expert
        self.use_uncond_expert = use_uncond_expert
        self.router_weight_mode = router_weight_mode

        self.routing_contrastive_lam = routing_contrastive_lam
        self.use_top_k_for_routing_contrastive = use_top_k_for_routing_contrastive
        self.routing_contrastive_temperature = routing_contrastive_temperature

        phase_metric_config = phase_metric_config or {}
        self.phase_metric_shuffle_timestep = bool(
            phase_metric_config.get('shuffle_timestep', False)
        )
        if bool(phase_metric_config.get('enabled', False)):
            self.phase_metric = PhaseConditionedRoutingMetric(
                hidden_size=hidden_size,
                num_experts=num_routed_experts,
                rank=int(phase_metric_config.get('rank', 8)),
                num_fourier_bands=int(
                    phase_metric_config.get('num_fourier_bands', 4)
                ),
                num_train_timesteps=float(
                    phase_metric_config.get('num_train_timesteps', 1000)
                ),
                scale=float(phase_metric_config.get('scale', 0.25)),
                init_seed=int(phase_metric_config.get('init_seed', 1729)),
            )
        else:
            self.phase_metric = None
        
        self.experts = nn.ModuleList(
            [MoeMLP(hidden_size=hidden_size, intermediate_size=moe_intermediate_size) 
             for _ in range(self.num_experts)]
        )
        
        if use_shared_expert:
            self.shared_expert = MoeMLP(
                hidden_size=hidden_size, 
                intermediate_size=shared_expert_intermediate_size
            )
        
        self._init_weights()

    @property
    def _label_partition(self):
        return _moe_runtime_state(self)["label_partition"]

    @_label_partition.setter
    def _label_partition(self, value):
        _moe_runtime_state(self)["label_partition"] = value

    @property
    def _skip_contrastive_loss(self):
        return _moe_runtime_state(self)["skip_contrastive_loss"]

    @_skip_contrastive_loss.setter
    def _skip_contrastive_loss(self, value):
        _moe_runtime_state(self)["skip_contrastive_loss"] = bool(value)

    @property
    def _zero_sync_contrastive(self):
        return _moe_runtime_state(self)["zero_sync_contrastive"]

    @_zero_sync_contrastive.setter
    def _zero_sync_contrastive(self, value):
        _moe_runtime_state(self)["zero_sync_contrastive"] = bool(value)

    def set_label_partition(self, partition):
        self._label_partition = partition

    def _get_label_partition(self, labels, batch_size, *, uncond_label=1000, prefix_limit=None):
        partition = self._label_partition
        if (
            partition is not None
            and partition.labels is labels
            and partition.labels_version is not None
            and partition.labels_version == _tensor_version(labels)
            and partition.batch_size == batch_size
            and partition.uncond_label == uncond_label
            and (prefix_limit is None or partition.prefix_limit == prefix_limit)
        ):
            return partition
        return build_label_partition(
            labels,
            uncond_label=uncond_label,
            prefix_limit=prefix_limit,
            expected_batch_size=batch_size,
        )

    def _routing_cosines(self, tokens, hidden_states, labels):
        unit = F.normalize(tokens, p=2, dim=1)
        centers = F.normalize(self.cluster_centers, p=2, dim=1)
        scores = unit @ centers.T
        state = _moe_runtime_state(self)
        if hidden_states.is_cuda and "routing_inputs" in state:
            state["routing_inputs"] = _RoutingInputs(
                hidden_states, _tensor_version(hidden_states),
                labels, _tensor_version(labels) if labels is not None else None,
                _tensor_version(self.cluster_centers),
                tokens, unit, centers, scores,
            )
        return unit, centers, scores

    def _save_routing_choices(self, indices, weights):
        cached = _moe_runtime_state(self).get("routing_inputs")
        if cached is not None:
            cached.indices = indices
            cached.weights = weights

    def _cached_routing_inputs(self, hidden_states, labels):
        cached = _moe_runtime_state(self).get("routing_inputs")
        if (
            cached is None or cached.hidden is not hidden_states or cached.labels is not labels
            or cached.hidden_version != _tensor_version(hidden_states)
            or cached.center_version != _tensor_version(self.cluster_centers)
            or (labels is not None and cached.label_version != _tensor_version(labels))
        ):
            return None
        return cached

    def compute_router(self, hidden_states, labels, timestep=None):
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        flat_input = hidden_states.view(-1, self.hidden_size)

        phase_timesteps = None
        if self.phase_metric is not None:
            if timestep is None:
                raise ValueError(
                    'phase-conditioned routing requires the scalar timestep'
                )
            phase_timesteps = timestep.reshape(-1).to(device=device)
            if phase_timesteps.numel() != batch_size:
                raise ValueError(
                    'timestep must contain one value per batch sample; got '
                    f'{phase_timesteps.numel()} for batch size {batch_size}'
                )
            if self.phase_metric_shuffle_timestep:
                # Control arm: route every image with the phase of an
                # unrelated timestep drawn from the training distribution
                # (config.py's logit-normal(0, 1) at shift 1). A within-batch
                # roll broke the pairing only in training: all images in a
                # sampling batch share one timestep, so it changed nothing.
                phase_timesteps = self.phase_metric.num_train_timesteps * (
                    torch.sigmoid(torch.randn(batch_size, device=device))
                )

        if self.use_uncond_expert and labels is not None:
            partition = self._get_label_partition(labels, batch_size)
            all_cond = partition.all_cond
            has_cond = partition.has_cond and seq_len > 0
            has_uncond = partition.has_uncond and seq_len > 0
        else:
            if labels is not None and labels.numel() != batch_size:
                raise RuntimeError(
                    f"labels shape {tuple(labels.shape)} is invalid for batch_size={batch_size}"
                )
            partition = None
            all_cond = True
            has_cond = batch_size > 0 and seq_len > 0
            has_uncond = False

        weights_dtype = torch.get_default_dtype()
        if all_cond and has_cond:
            cond_input = flat_input
            input_norm, cluster_norm, cos_sim = self._routing_cosines(cond_input, hidden_states, labels)

            if self.phase_metric is not None:
                cond_timesteps = phase_timesteps.repeat_interleave(seq_len)
                metric_delta = self.phase_metric(
                    input_norm,
                    cluster_norm,
                    cond_timesteps,
                )
                cos_sim = cos_sim + metric_delta

            if self.router_weight_mode == "softmax":
                cond_weights = F.softmax(cos_sim, dim=1)
            elif self.router_weight_mode == "sigmoid":
                sigmoid_scale = 1.0
                cond_weights = torch.sigmoid(cos_sim * sigmoid_scale)
            elif self.router_weight_mode == "identity":
                cond_weights = cos_sim
            else:
                raise ValueError(f"Unsupported router_weight_mode: {self.router_weight_mode}")

            topk_scores, topk_idx = torch.topk(cond_weights, k=self.top_k, dim=1)
            router_weights = topk_scores.to(weights_dtype).view(batch_size, seq_len, self.top_k)
            expert_indices = topk_idx.view(batch_size, seq_len, self.top_k).clone()
        else:
            router_weights = torch.zeros(
                batch_size, seq_len, self.top_k, device=device, dtype=weights_dtype,
            )
            expert_indices = torch.zeros(
                batch_size, seq_len, self.top_k, device=device, dtype=torch.long,
            )
            if has_uncond:
                router_weights[partition.uncond_image_idx, :, 0] = 1.0
                expert_indices[partition.uncond_image_idx] = self.num_experts - 1

            if has_cond:
                cond_input = flat_input.view(batch_size, seq_len, self.hidden_size).index_select(
                    0, partition.cond_image_idx
                ).reshape(-1, self.hidden_size)
                input_norm, cluster_norm, cos_sim = self._routing_cosines(cond_input, hidden_states, labels)

                if self.phase_metric is not None:
                    cond_timesteps = phase_timesteps.index_select(
                        0, partition.cond_image_idx
                    ).repeat_interleave(seq_len)
                    metric_delta = self.phase_metric(
                        input_norm,
                        cluster_norm,
                        cond_timesteps,
                    )
                    # Keep the Base path untouched when the feature is disabled.
                    # Promotion here retains the phase residual's float32
                    # resolution before expert selection under autocast.
                    cos_sim = cos_sim + metric_delta

                if self.router_weight_mode == "softmax":
                    cond_weights = F.softmax(cos_sim, dim=1)
                elif self.router_weight_mode == "sigmoid":
                    sigmoid_scale = 1.0
                    cond_weights = torch.sigmoid(cos_sim * sigmoid_scale)
                elif self.router_weight_mode == "identity":
                    cond_weights = cos_sim
                else:
                    raise ValueError(f"Unsupported router_weight_mode: {self.router_weight_mode}")

                topk_scores, topk_idx = torch.topk(cond_weights, k=self.top_k, dim=1)

                num_cond = int(partition.cond_image_idx.shape[0])
                selected_weights = topk_scores.to(router_weights.dtype)
                self._save_routing_choices(topk_idx, selected_weights)
                router_weights[partition.cond_image_idx] = selected_weights.view(num_cond, seq_len, self.top_k)
                expert_indices[partition.cond_image_idx] = topk_idx.view(
                    num_cond, seq_len, self.top_k
                )

        ### load balancing loss (not used in ProMoE)
        if self.training and self.alpha > 0.0:
            cond_batch_size = (labels != 1000).sum()
            if self.router_weight_mode != "softmax":
                scores_for_aux = F.softmax(cond_weights, dim=1)
            else:
                scores_for_aux = cond_weights
            aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            topk_idx_for_aux_loss = topk_idx.view(cond_batch_size, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(cond_batch_size, seq_len, -1)
                ce = torch.zeros(cond_batch_size, self.num_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss, torch.ones(cond_batch_size, seq_len * aux_topk, device=hidden_states.device)).div_(seq_len * aux_topk / self.num_routed_experts)
                load_balance_loss = (ce * scores_for_seq_aux.mean(dim = 1)).sum(dim = 1).mean() * self.alpha
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.num_routed_experts)
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.num_routed_experts
                load_balance_loss = (Pi * fi).sum() * self.alpha
        else:
            load_balance_loss = None
        
        return router_weights, expert_indices, load_balance_loss

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        timestep: torch.Tensor = None,
    ):
        ### token assignment
        if self.phase_metric is None:
            router_weights, expert_indices, load_balance_loss = (
                self.compute_router(hidden_states, labels)
            )
        else:
            router_weights, expert_indices, load_balance_loss = (
                self.compute_router(hidden_states, labels, timestep)
            )
        batch_size, seq_len, hidden_dim = hidden_states.shape

        flat_input = hidden_states.view(-1, hidden_dim)
        flat_indices = expert_indices.view(-1, self.top_k)

        layout = [] if (
            self.training and self.top_k == 1 and self.routing_contrastive_lam > 0
            and self._zero_sync_contrastive and hidden_states.dtype == torch.float32
            and _can_use_triton_ops(hidden_states)
        ) else None
        final_output = self._dispatch_experts(
            hidden_states, router_weights, expert_indices, layout, flat_input=flat_input,
        )

        loss = load_balance_loss  # None
        ### routing contrastive loss
        if (
            self.training
            and self.routing_contrastive_lam > 0
            and not self._skip_contrastive_loss
            and getattr(self, "_phase", None) != "teacher"
        ):
            partition = self._get_label_partition(labels, batch_size) if self.use_uncond_expert else None
            cond_images = batch_size if partition is None else partition.cond_image_idx.numel()
            contrastive = self.compute_routing_contrastive_loss
            impl = getattr(type(self), "_segmented_contrastive_impl", None)
            use_segments = (
                layout and cond_images * seq_len >= (1 if self.use_top_k_for_routing_contrastive else 2)
                and "compute_routing_contrastive_loss" not in self.__dict__
                and impl is not None and getattr(contrastive, "__func__", None) is impl
                and getattr(self, "contrastive_source", "student") == "student"
            )
            if use_segments:
                order, ends = layout[0]
                ends = ends[:self.num_routed_experts]
                counts = ends - F.pad(ends[:-1], (1, 0))
                means = segmented_cluster_means(flat_input, order, ends)
                routing_contrastive_loss = self._contrastive_from_cluster_means(means, counts > 0)
            else:
                if partition is None or partition.all_cond:
                    cond_embeddings, cond_indices = flat_input, flat_indices
                elif partition.has_cond:
                    cached = self._cached_routing_inputs(hidden_states, labels)
                    cond_embeddings = cached.tokens if cached is not None else flat_input.view(
                        batch_size, seq_len, hidden_dim
                    ).index_select(0, partition.cond_image_idx).reshape(-1, hidden_dim)
                    cond_indices = cached.indices if cached is not None and cached.indices is not None else (
                        expert_indices.index_select(0, partition.cond_image_idx).reshape(-1, self.top_k)
                    )
                else:
                    cond_embeddings, cond_indices = flat_input[:0], flat_indices[:0]
                assignments = cond_indices if self.use_top_k_for_routing_contrastive else cond_indices[:, 0]
                routing_contrastive_loss = contrastive(
                    cond_embeddings, assignments, use_top_k=self.use_top_k_for_routing_contrastive
                )

            routing_contrastive_loss = routing_contrastive_loss * self.routing_contrastive_lam
            if loss is not None:
                loss += routing_contrastive_loss
            else:
                loss = routing_contrastive_loss

        return final_output, loss

    _can_merge_block_residual = forward

    def _dispatch_experts(self, hidden_states, router_weights, expert_indices, layout=None, *, flat_input=None):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        if flat_input is None:
            flat_input = hidden_states.reshape(-1, hidden_dim)
        flat_weights = router_weights.reshape(-1, self.top_k)
        flat_indices = expert_indices.reshape(-1, self.top_k)
        total_tokens = batch_size * seq_len
        ### process routed experts and unconditional expert
        request = _moe_runtime_state(self).get("expert_input")
        if request is not None and request[0] is not hidden_states:
            request = None
        merged_shared = False
        use_grouped, grouped_cap = can_use_grouped_gemm(self.experts, hidden_states)
        if use_grouped and grouped_cap is not None:
            opts = {}
            slots = None if self.training else _SAMPLE_LOAD_SLOTS.get()
            slot = slots.get(self) if slots is not None else None
            if slot is not None:
                layout = []
            if layout is not None:
                opts["routing_layout"] = layout
            if request is not None:
                _, projected, residual, gate, completed = request
                if projected is not None:
                    opts["projected_input"] = _UsePrefetchedDtype.apply(hidden_states, projected.detach()).view_as(flat_input)
                if (
                    self.use_shared_expert and type(self.shared_expert) is MoeMLP
                    and not any(has_module_hooks(module) for module in self.shared_expert.modules())
                ):
                    shared_input = hidden_states if projected is None else _UsePrefetchedDtype.apply(
                        hidden_states, projected.detach()
                    )
                    opts["shared_output"] = self.shared_expert(shared_input)
                    merged_shared = True
                if residual is not None and (merged_shared or not self.use_shared_expert):
                    opts.update(residual=residual, residual_gate=gate)
                    completed.append(True)
            final_output = grouped_moe_mlp_forward(
                self.experts,
                flat_input,
                flat_indices,
                flat_weights,
                top_k=self.top_k,
                grouped_mm_fn=grouped_cap.op,
                pass_out_dtype=grouped_cap.pass_out_dtype,
                contiguous_b=grouped_cap.contiguous_b,
                align=grouped_cap.align,
                requires_padding=grouped_cap.requires_padding,
                compute_dtype=torch.bfloat16,
                **opts,
            )
            if slot is not None:
                _, raw_offs = layout[0]
                slot.offsets.add_(raw_offs[:self.num_routed_experts])
        else:
            if not self.training:
                _record_sample_indices(self, flat_indices)
            final_output = torch.zeros(total_tokens, hidden_dim, device=hidden_states.device)
            for expert_id in range(self.num_experts):
                expert_mask = (flat_indices == expert_id).any(dim=1)
                token_ids = torch.where(expert_mask)[0]
                if token_ids.numel() > 0:
                    expert_input = flat_input[token_ids]
                    expert_weight_mask = (flat_indices[token_ids] == expert_id)
                    expert_weights = flat_weights[token_ids] * expert_weight_mask.float()
                    combined_weights = expert_weights.sum(dim=1)
                    expert_output = self.experts[expert_id](expert_input)
                    weighted_output = expert_output * combined_weights.unsqueeze(1)
                    final_output.index_add_(0, token_ids, weighted_output)
                else:
                    dummy_input = torch.zeros(1, hidden_dim, device=hidden_states.device)
                    dummy_output = self.experts[expert_id](dummy_input).float()
                    final_output[0] += dummy_output[0] * 0

        final_output = final_output.view(batch_size, seq_len, hidden_dim)

        ### process shared experts
        if self.use_shared_expert and not merged_shared:
            shared_output = self.shared_expert(hidden_states)
            final_output += shared_output

        return final_output

    def compute_routing_contrastive_loss(self, token_embeddings, cluster_assignments, use_top_k=False):
        """
        cluster_centers: [num_clusters, hidden_size]
        token_embeddings: [num_tokens, hidden_size]
        cluster_assignments:
            - use_top_k=False: [num_tokens]
            - use_top_k=True: [num_tokens, top_k]
        """
        cluster_centers = self.cluster_centers
        num_clusters = cluster_centers.size(0)
        device = cluster_centers.device
        if token_embeddings.shape[0] == 0 or (not use_top_k and token_embeddings.shape[0] < 2):
            # Zero-sync fast path matching the legacy early return so an all-uncond
            # (or single-token top-1) batch leaves cluster_centers.grad as None with default dtype.
            return torch.zeros((), device=device)

        work_dtype = token_embeddings.dtype
        accum_dtype = (
            torch.float32
            if work_dtype in (torch.float16, torch.bfloat16)
            else work_dtype
        )

        cluster_ids = torch.arange(
            num_clusters,
            device=device,
            dtype=cluster_assignments.dtype,
        )
        if use_top_k:
            membership = (
                cluster_assignments.unsqueeze(-1)
                == cluster_ids.view(1, 1, num_clusters)
            ).any(dim=1)
        else:
            membership = (
                cluster_assignments.reshape(-1, 1) == cluster_ids.unsqueeze(0)
            )

        with torch.autocast(device_type=device.type, enabled=False):
            membership_f = membership.to(accum_dtype)
            counts = membership_f.sum(dim=0)
            valid = counts > 0
            num_valid = valid.sum()
            if not getattr(self, "_zero_sync_contrastive", False) and int(num_valid.item()) < 2:
                return torch.zeros((), device=device)
            sums = membership_f.T @ token_embeddings.to(accum_dtype)
            cluster_means = (sums / counts.clamp_min(1).unsqueeze(1)).to(work_dtype)

        # The image-wise expert pool also calls this method on its prototypes.
        return SparseMoeBlock._contrastive_from_cluster_means(self, cluster_means, valid, num_valid)

    _segmented_contrastive_impl = compute_routing_contrastive_loss

    def _contrastive_from_cluster_means(self, cluster_means, valid, num_valid=None):
        cluster_centers = self.cluster_centers
        num_clusters = cluster_centers.size(0)
        device = cluster_centers.device
        if num_valid is None:
            num_valid = valid.sum()
        row_active = valid & (num_valid >= 2)
        safe_centers = torch.where(
            row_active.unsqueeze(1),
            cluster_centers,
            cluster_centers.new_ones(()),
        )
        safe_means = torch.where(
            row_active.unsqueeze(1),
            cluster_means,
            cluster_means.new_ones(()),
        )
        centers_norm = F.normalize(safe_centers, p=2, dim=1)
        means_norm = F.normalize(safe_means, p=2, dim=1)
        sim_matrix = centers_norm @ means_norm.T

        logits = sim_matrix / self.routing_contrastive_temperature
        eye_mask = torch.eye(num_clusters, device=device, dtype=torch.bool)
        col_mask = (row_active.unsqueeze(1) & row_active.unsqueeze(0)) | eye_mask
        masked_logits = logits.masked_fill(~col_mask, float("-inf"))
        targets = torch.arange(num_clusters, device=device, dtype=torch.long)
        per_row_nll = F.cross_entropy(masked_logits, targets, reduction="none")
        nll_dtype = per_row_nll.dtype
        reduce_dtype = (
            torch.float32
            if nll_dtype in (torch.float16, torch.bfloat16)
            else nll_dtype
        )
        loss = (
            torch.where(
                row_active,
                per_row_nll.to(reduce_dtype),
                torch.zeros((), device=device, dtype=reduce_dtype),
            ).sum()
            / num_valid.clamp_min(1).to(reduce_dtype)
        ).to(nll_dtype)
        return loss

    def _init_weights(self):
        nn.init.normal_(self.cluster_centers, mean=0.0, std=0.02)


#################################################################################
#                                 Core ProMoE Model                            #
#################################################################################

class _UsePrefetchedDtype(torch.autograd.Function):
    @staticmethod
    def forward(ctx, original, prefetched):
        ctx.dtype = original.dtype
        return prefetched.view_as(prefetched)

    @staticmethod
    def backward(ctx, grad):
        # Each consumer converts separately, before gradients are accumulated.
        return grad.to(ctx.dtype), None


def moe_ffn_forward(mlp, norm, x, shift, scale, gate, labels, *, timestep=None, teacher_only=False, teacher_prefix=False):
    standard_forward = "forward" not in mlp.__dict__
    use_prefetched = (
        standard_forward and not teacher_only and type(x) is torch.Tensor and x.is_cuda
        and isinstance(mlp, SparseMoeBlock) and mlp.top_k == 1
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and is_moe_grouped_gemm_enabled() and is_triton_available()
        and os.environ.get("PROMOE_TRITON_FUSED_MOE_EPILOGUE", "1").strip() != "0"
        and os.environ.get("PROMOE_TRITON_FUSED_OPS", "1").strip() != "0"
        and not has_module_hooks(mlp)
    )
    if use_prefetched:
        hidden, projected = adaln_modulate(norm, x, shift, scale, also_bf16=True)
    else:
        hidden, projected = adaln_modulate(norm, x, shift, scale), None
    state = _moe_runtime_state(mlp)
    previous = state.get("expert_input")
    previous_routing = state.get("routing_inputs")
    previous_prefix = state.get("teacher_prefix")
    completed = []
    merge_residual = (
        use_prefetched and not torch.is_grad_enabled()
        and getattr(mlp.forward, "__func__", None) is type(mlp)._can_merge_block_residual
    )
    residual = x if merge_residual else None
    if use_prefetched:
        state["expert_input"] = (hidden, projected, residual, gate, completed)
    state["routing_inputs"] = None
    if teacher_prefix and standard_forward:
        state["teacher_prefix"] = True
    try:
        if teacher_only and standard_forward:
            mlp._record_teacher_only(hidden, labels)
            return None
        result, loss = mlp(hidden, labels) if timestep is None else mlp(hidden, labels, timestep)
    finally:
        if previous is None:
            state.pop("expert_input", None)
        else:
            state["expert_input"] = previous
        if previous_prefix is None:
            state.pop("teacher_prefix", None)
        else:
            state["teacher_prefix"] = previous_prefix
        if previous_routing is None:
            state.pop("routing_inputs", None)
        else:
            state["routing_inputs"] = previous_routing
    if loss is not None:
        result = AddAuxiliaryLoss.apply(result, loss)
    if completed:
        return result
    return fused_gated_residual_add(x if result.shape[0] == x.shape[0] else x[:result.shape[0]],
                                   gate if result.shape[0] == x.shape[0] else gate[:result.shape[0]], result)


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, head_dim=None, mlp_ratio=4.0, 
                 use_swiglu=False, MoE_config=None,
                 use_moe=False,
                 **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, head_dim=head_dim, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.use_moe = use_moe
        if use_moe:
            if use_swiglu==False:
                approx_gelu = lambda: nn.GELU(approximate="tanh")
                self.mlp = SparseMoeBlock(hidden_size=hidden_size, **MoE_config)
            else:
                self.mlp = SparseMoeBlock(hidden_size=hidden_size, **MoE_config)
        else:
            if use_swiglu==False:
                approx_gelu = lambda: nn.GELU(approximate="tanh")
                self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
            else:
                self.mlp = MoeMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim, )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, label, timestep=None, *, c_silu=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_from_condition(
            self.adaLN_modulation, c, c_silu
        ).chunk(6, dim=1)
        attn_input = adaln_modulate(self.norm1, x, shift_msa, scale_msa, linear_consumer=self.attn)
        x = fused_gated_residual_add(x, gate_msa, self.attn(attn_input))
        if self.use_moe:
            return moe_ffn_forward(self.mlp, self.norm2, x, shift_mlp, scale_mlp, gate_mlp, label,
                                   timestep=timestep if self.mlp.phase_metric is not None else None)
        mlp_input = adaln_modulate(self.norm2, x, shift_mlp, scale_mlp, linear_consumer=self.mlp)
        return fused_gated_residual_add(x, gate_mlp, self.mlp(mlp_input))


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        qk_norm=False,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
        use_swiglu=False,
        MoE_config=None,
        head_dim=None,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.MoE_config = MoE_config
        use_moe_flag = [True] * depth
        if self.MoE_config.interleave:
            use_moe_flag = [i%2==1 for i in range(depth)]
        print(use_moe_flag)

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob, return_labels=True)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads // (1 if use_moe_flag[i] else 1), head_dim=head_dim, mlp_ratio=mlp_ratio, qk_norm=qk_norm, 
                     use_swiglu=use_swiglu, MoE_config=MoE_config, use_moe=use_moe_flag[i]) for i in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.init_MoeMLP= MoE_config.init_MoeMLP
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # new init 
        def init_MoeMLP(module, std=0.006):
            nn.init.normal_(module.gate_proj.weight, std=std)
            nn.init.normal_(module.up_proj.weight, std=std)
            nn.init.normal_(module.down_proj.weight, std=std)
        if self.init_MoeMLP:
            for block in self.blocks:
                for expert in block.mlp.experts:
                    init_MoeMLP(expert)
            print("init MoE related module with std 0.006 like DeepSeek-MoE")

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, timestep, context, **kwargs):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        timestep: (N,) tensor of diffusion timesteps
        context: (N,) tensor of class labels
        """
        y = context
        if len(x.shape) != 4:
            x = x.squeeze(2)

        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(timestep)                   # (N, D)
        y, labels = self.y_embedder(y, self.training)    # (N, D)
        c = t + y                                # (N, D)
        moe_blocks = [block.mlp for block in self.blocks if block.use_moe]
        partition = (
            build_label_partition(labels, uncond_label=1000, expected_batch_size=x.shape[0])
            if moe_blocks
            else None
        )
        prev_state = [
            (moe_block._label_partition, moe_block._zero_sync_contrastive)
            for moe_block in moe_blocks
        ]
        try:
            for moe_block in moe_blocks:
                moe_block.set_label_partition(partition)
                moe_block._zero_sync_contrastive = True
            c_silu = precompute_modulation_silu(c)
            for block in self.blocks:
                kwargs = {"c_silu": c_silu} if (
                    c_silu is not None and getattr(block.forward, "__func__", None) is DiTBlock.forward
                    and not has_forward_hooks(block)
                ) else {}
                if block.use_moe and block.mlp.phase_metric is not None:
                    x = block(x, c, labels, timestep, **kwargs)
                else:
                    x = block(x, c, labels, **kwargs)
        finally:
            for moe_block, (prev_partition, prev_zero_sync) in zip(moe_blocks, prev_state):
                moe_block.set_label_partition(prev_partition)
                moe_block._zero_sync_contrastive = prev_zero_sync
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)

        return x 

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        if isinstance(model_out, tuple):
            model_out = model_out[0]
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
