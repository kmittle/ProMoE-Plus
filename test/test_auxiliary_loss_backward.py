import contextlib
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models import models_ProMoE_TC as conference
from models import models_ProMoE_TC_clean_route_corr_router as clean_corr
from models import models_ProMoE_TC_group_align as mae
from models import models_ProMoE_TC_repa as repa
from models import models_ProMoE_TC_repa_MoS as mos
from models import models_ProMoE_TC_repa_multi_align as multi_align
from models.auxiliary_loss import (
    AddAuxiliaryLoss,
    backward_with_auxiliary_loss,
    scale_auxiliary_loss_backward,
    suppress_auxiliary_loss_backward,
)
from repa.loss import compute_repa_loss
from test.test_models_ProMoE_TC_corr_router import (
    BATCH,
    LABELS,
    MODEL_KWARGS,
    SEQ_LEN,
    batch,
    corr_config,
    model_inputs,
    moe_config,
    perturb,
    route_config,
)


class _LegacyAddAuxiliaryLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, loss):
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, grad_loss


def _auxiliary_gradient():
    x = torch.tensor([3.0], requires_grad=True)
    aux = torch.tensor(2.0, requires_grad=True)
    objective = AddAuxiliaryLoss.apply(x, aux).square().sum()
    grad_x, grad_aux = torch.autograd.grad(objective, (x, aux), allow_unused=True)
    torch.testing.assert_close(grad_x, torch.tensor([6.0]), atol=0, rtol=0)
    return None if grad_aux is None else grad_aux.item()


class AuxiliaryBackwardScopeTests(unittest.TestCase):
    def test_legacy_imports_reference_the_shared_implementation(self):
        for module in (conference, repa, mos, multi_align, mae):
            self.assertIs(module.AddAuxiliaryLoss, AddAuxiliaryLoss)
        for module in (conference, multi_align):
            self.assertIs(module.suppress_auxiliary_loss_backward, suppress_auxiliary_loss_backward)

    def test_nested_scales_and_suppression(self):
        self.assertEqual(_auxiliary_gradient(), 1.0)
        with scale_auxiliary_loss_backward(0.25):
            self.assertEqual(_auxiliary_gradient(), 0.25)
            with scale_auxiliary_loss_backward(2.0):
                self.assertEqual(_auxiliary_gradient(), 2.0)
            self.assertEqual(_auxiliary_gradient(), 0.25)
            with conference.suppress_auxiliary_loss_backward():
                with multi_align.suppress_auxiliary_loss_backward(), scale_auxiliary_loss_backward(4):
                    self.assertIsNone(_auxiliary_gradient())
                self.assertIsNone(_auxiliary_gradient())
            self.assertEqual(_auxiliary_gradient(), 0.25)
        self.assertEqual(_auxiliary_gradient(), 1.0)

    def test_exceptions_restore_outer_state(self):
        with scale_auxiliary_loss_backward(0.25):
            with self.assertRaisesRegex(RuntimeError, "backward failed"):
                with suppress_auxiliary_loss_backward(), scale_auxiliary_loss_backward(2.0):
                    self.assertIsNone(_auxiliary_gradient())
                    raise RuntimeError("backward failed")
            self.assertEqual(_auxiliary_gradient(), 0.25)
        with self.assertRaisesRegex(RuntimeError, "backward failed"):
            with scale_auxiliary_loss_backward(3.0):
                raise RuntimeError("backward failed")
        self.assertEqual(_auxiliary_gradient(), 1.0)

    def test_concurrent_backward_calls_use_their_own_scale(self):
        barrier = threading.Barrier(2, timeout=10)

        def run_backward(scale):
            with scale_auxiliary_loss_backward(scale):
                barrier.wait()
                return _auxiliary_gradient()

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(run_backward, 0.25)
            second = executor.submit(run_backward, 2.0)
            self.assertEqual(first.result(), 0.25)
            self.assertEqual(second.result(), 2.0)

    def test_invalid_scales_do_not_change_the_active_scale(self):
        with scale_auxiliary_loss_backward(0.25):
            for scale in (0, -1, float("nan"), float("inf"), float("-inf")):
                with self.subTest(scale=scale), self.assertRaises(ValueError):
                    with scale_auxiliary_loss_backward(scale):
                        self.fail("invalid scale accepted")
            for scale in (True, "2", None, 1j):
                with self.subTest(scale=scale), self.assertRaises(TypeError):
                    with scale_auxiliary_loss_backward(scale):
                        self.fail("invalid scale accepted")
            self.assertEqual(_auxiliary_gradient(), 0.25)

    def test_backward_scope_reaches_autograd_worker(self):
        worker_threads = []

        class ReentrantBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, depth):
                ctx.depth = depth
                return x

            @staticmethod
            def backward(ctx, grad_output):
                with torch.enable_grad():
                    x = torch.ones((), requires_grad=True)
                    if ctx.depth:
                        result = ReentrantBackward.apply(x, ctx.depth - 1)
                    else:
                        worker_threads.append(threading.get_ident())
                        result = AddAuxiliaryLoss.apply(x, x)
                nested_grad, = torch.autograd.grad(result, x, grad_output)
                return nested_grad, None

        x = torch.ones((), requires_grad=True)
        # Beyond PyTorch's reentrant depth limit, even CPU backward uses a worker.
        with scale_auxiliary_loss_backward(0.25):
            grad, = torch.autograd.grad(ReentrantBackward.apply(x, 64), x)
            self.assertEqual(grad.item(), 1.25)
            with suppress_auxiliary_loss_backward():
                grad, = torch.autograd.grad(ReentrantBackward.apply(x, 64), x)
                self.assertEqual(grad.item(), 1.0)
        self.assertEqual(len(worker_threads), 2)
        self.assertNotIn(threading.get_ident(), worker_threads)


class GradScalerTests(unittest.TestCase):
    def test_cpu_grad_scaler_matches_explicit_loss_before_and_after_unscale(self):
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=128.0, growth_interval=1)
        explicit_scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=128.0, growth_interval=1)
        parameter = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
        reference = torch.nn.Parameter(parameter.detach().clone())
        optimizer = torch.optim.SGD([parameter], lr=0.125)
        explicit_optimizer = torch.optim.SGD([reference], lr=0.125)

        for step_scale in (128.0, 256.0):
            self.assertEqual(scaler.get_scale(), step_scale)
            for microstep in range(4):
                target = torch.full_like(parameter, microstep / 4)
                aux = 0.5 * parameter.square().sum()
                prediction = AddAuxiliaryLoss.apply(parameter, aux)
                backward_with_auxiliary_loss(F.mse_loss(prediction, target), scaler, 4)

                explicit_aux = 0.5 * reference.square().sum()
                explicit_loss = F.mse_loss(reference, target) + explicit_aux
                explicit_scaler.scale(explicit_loss / 4).backward()
                torch.testing.assert_close(parameter.grad, reference.grad, atol=0, rtol=0)

            scaler.unscale_(optimizer)
            explicit_scaler.unscale_(explicit_optimizer)
            torch.testing.assert_close(parameter.grad, reference.grad, atol=0, rtol=0)
            for active_scaler, active_optimizer in (
                (scaler, optimizer), (explicit_scaler, explicit_optimizer)
            ):
                active_scaler.step(active_optimizer)
                active_scaler.update()
                active_optimizer.zero_grad(set_to_none=True)
            torch.testing.assert_close(parameter, reference, atol=0, rtol=0)

    def test_half_auxiliary_overflow_reaches_the_scaler(self):
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=65536.0)
        parameter = torch.nn.Parameter(torch.tensor(2.0))
        optimizer = torch.optim.SGD([parameter], lr=0.125)
        prediction = AddAuxiliaryLoss.apply(parameter, parameter.half())
        backward_with_auxiliary_loss(prediction.square(), scaler, 1)
        self.assertTrue(torch.isinf(parameter.grad))
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(parameter.item(), 2.0)
        self.assertEqual(scaler.get_scale(), 32768.0)


_REPA_CONFIG = dict(encoder_depth=2, z_dims=[8], projector_dim=16)
_MODEL_CASES = (
    ("ProMoE_TC", conference.DiT, {}),
    (
        "ProMoE_TC_B_clean_route_corr_router",
        clean_corr.DiT,
        dict(
            clean_route_config=route_config(align_lam=0.1),
            corr_router_config=corr_config(no_reference_prob=0.0),
        ),
    ),
    ("REPA", repa.DiT, dict(repa_config=_REPA_CONFIG)),
    (
        "MoS-REPA",
        mos.DiT,
        dict(repa_config=dict(_REPA_CONFIG, num_teacher_blocks=3, mos_random_prob=0.0)),
    ),
    ("MAE", mae.DiT, {}),
)


def _build_model(model_class, kwargs):
    balance = 0.03 if model_class is conference.DiT else 0
    config = moe_config(load_balance_loss_coef=balance)
    with torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
        torch.random.default_generator.manual_seed(0)
        model = model_class(
            **MODEL_KWARGS, learn_sigma=False, MoE_config=config, **kwargs
        )
    return perturb(model).train()


def _model_objective(model, seed, autocast=False):
    x, timestep, z, noise, sigma = batch(seed=seed)
    kwargs = {"context": LABELS}
    teacher = torch.randn(3, BATCH, SEQ_LEN, 8, generator=torch.Generator().manual_seed(seed))
    if isinstance(model, clean_corr.DiT):
        kwargs = model_inputs("clean_corr", LABELS, z, noise, sigma, generator_seed=seed)
    elif isinstance(model, mos.DiT):
        kwargs["teacher_all_z"] = teacher
    elif isinstance(model, mae.DiT):
        kwargs["return_block_features"] = True
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        torch.random.default_generator.manual_seed(seed)
        result = model(x, timestep, **kwargs)

    alignment = None
    if isinstance(model, repa.DiT):
        prediction, projections = result
        alignment = compute_repa_loss(teacher[-1], projections)
    elif isinstance(model, mos.DiT):
        prediction, alignment = result
    elif isinstance(model, mae.DiT):
        prediction, features = result
        half = BATCH // 2
        alignment = torch.stack([
            -F.cosine_similarity(feature[:half], feature[half:], dim=-1).mean()
            for feature in features
        ]).mean()
    else:
        prediction = result

    mse = F.mse_loss(prediction.float(), (noise - z).squeeze(2))
    return prediction, mse if alignment is None else mse + 0.5 * alignment


class ModelAuxiliaryBackwardTests(unittest.TestCase):
    def assert_same_bits(self, actual, expected, message=None):
        self.assertEqual(actual.dtype, expected.dtype, message)
        self.assertEqual(actual.shape, expected.shape, message)
        actual_bytes = actual.detach().reshape(-1).contiguous().view(torch.uint8)
        expected_bytes = expected.detach().reshape(-1).contiguous().view(torch.uint8)
        self.assertTrue(torch.equal(actual_bytes, expected_bytes), message)

    def assert_parameter_grads(self, model, reference, *, exact=False):
        expected_grads = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            expected = expected_grads[name].grad
            if expected is None:
                self.assertIsNone(parameter.grad, name)
            elif exact:
                self.assert_same_bits(parameter.grad, expected, name)
            else:
                torch.testing.assert_close(
                    parameter.grad, expected, rtol=2e-5, atol=3e-7,
                    msg=lambda difference: f"{name}: {difference}",
                )

    def test_grad_mix_one_is_bit_identical_to_legacy_backward(self):
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        for name, model_class, kwargs in _MODEL_CASES:
            for autocast in (False, True):
                with self.subTest(model=name, autocast=autocast):
                    model = _build_model(model_class, kwargs)
                    reference = deepcopy(model)
                    prediction, loss = _model_objective(model, seed=1, autocast=autocast)
                    backward_with_auxiliary_loss(loss, scaler, 1)

                    with patch.object(AddAuxiliaryLoss, "apply", _LegacyAddAuxiliaryLoss.apply):
                        expected_prediction, expected_loss = _model_objective(
                            reference, seed=1, autocast=autocast
                        )
                    scaler.scale(expected_loss / 1).backward()
                    self.assert_same_bits(prediction, expected_prediction)
                    self.assert_parameter_grads(model, reference, exact=True)

    def test_grad_mix_four_matches_explicit_auxiliary_losses(self):
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        auxiliary_losses = []

        def collect_auxiliary_loss(activations, auxiliary_loss):
            if torch.is_grad_enabled() and auxiliary_loss.requires_grad:
                auxiliary_losses.append(auxiliary_loss)
            return activations

        for name, model_class, kwargs in _MODEL_CASES:
            with self.subTest(model=name):
                model = _build_model(model_class, kwargs)
                reference = deepcopy(model)
                for microstep in range(4):
                    prediction, loss = _model_objective(model, seed=microstep)
                    backward_with_auxiliary_loss(loss, scaler, 4)

                    auxiliary_losses.clear()
                    with patch.object(AddAuxiliaryLoss, "apply", collect_auxiliary_loss):
                        expected_prediction, explicit_loss = _model_objective(reference, seed=microstep)
                    self.assert_same_bits(prediction, expected_prediction)
                    self.assertEqual(len(auxiliary_losses), sum(block.use_moe for block in model.blocks))
                    if isinstance(model, clean_corr.DiT):
                        self.assertTrue(all(block.last_align_loss > 0 for block in model.moe_blocks()))
                    ((explicit_loss + sum(auxiliary_losses)) / 4).backward()
                self.assert_parameter_grads(model, reference)


if __name__ == "__main__":
    unittest.main()
