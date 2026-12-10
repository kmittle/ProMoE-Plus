"""CPU unit tests for cross-version PyTorch Adam/AdamW checkpoint resume validation."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

import train


class _PyTorch26StyleAdamW(torch.optim.AdamW):
    """Emulates PyTorch <=2.6 AdamW (no decoupled_weight_decay key), even on PyTorch >=2.7."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.defaults.pop("decoupled_weight_decay", None)
        for group in self.param_groups:
            group.pop("decoupled_weight_decay", None)

    def __setstate__(self, state):
        had_key = [
            "decoupled_weight_decay" in group
            for group in state.get("param_groups", [])
        ]
        super().__setstate__(state)
        for group, keep in zip(self.param_groups, had_key):
            if not keep:
                group.pop("decoupled_weight_decay", None)

    def step(self, closure=None):
        injected = []
        for group in self.param_groups:
            if "decoupled_weight_decay" not in group:
                group["decoupled_weight_decay"] = True
                injected.append(group)
        try:
            return super().step(closure=closure)
        finally:
            for group in injected:
                group.pop("decoupled_weight_decay", None)


class _PyTorch26StyleAdam(torch.optim.Adam):
    """Emulates PyTorch <=2.6 Adam (no decoupled_weight_decay key), even on PyTorch >=2.7."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.defaults.pop("decoupled_weight_decay", None)
        for group in self.param_groups:
            group.pop("decoupled_weight_decay", None)

    def __setstate__(self, state):
        had_key = [
            "decoupled_weight_decay" in group
            for group in state.get("param_groups", [])
        ]
        super().__setstate__(state)
        for group, keep in zip(self.param_groups, had_key):
            if not keep:
                group.pop("decoupled_weight_decay", None)

    def step(self, closure=None):
        injected = []
        for group in self.param_groups:
            if "decoupled_weight_decay" not in group:
                group["decoupled_weight_decay"] = False
                injected.append(group)
        try:
            return super().step(closure=closure)
        finally:
            for group in injected:
                group.pop("decoupled_weight_decay", None)


class _PyTorch29StyleAdamW(torch.optim.AdamW):
    """Emulates PyTorch >=2.7 AdamW with decoupled_weight_decay=True in param_groups."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.defaults["decoupled_weight_decay"] = True
        for group in self.param_groups:
            group["decoupled_weight_decay"] = True

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group["decoupled_weight_decay"] = True


class _PyTorch29StyleAdam(torch.optim.Adam):
    """Emulates PyTorch >=2.7 Adam with explicit decoupled_weight_decay option."""

    def __init__(self, params, decoupled_weight_decay=False, **kwargs):
        super().__init__(params, **kwargs)
        self.defaults["decoupled_weight_decay"] = decoupled_weight_decay
        for group in self.param_groups:
            group["decoupled_weight_decay"] = decoupled_weight_decay

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("decoupled_weight_decay", False)


class _DualAdamWAndAdam(torch.optim.AdamW, torch.optim.Adam):
    """Emulates PyTorch >=2.7 MRO where isinstance(opt, (AdamW, Adam)) are both True."""

    def __init__(self, params, lr=1e-4, weight_decay=0.0):
        defaults = dict(
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay,
            amsgrad=False,
            foreach=None,
            maximize=False,
            capturable=False,
            differentiable=False,
            fused=None,
            decoupled_weight_decay=True,
        )
        torch.optim.Optimizer.__init__(self, params, defaults)


def _sampler_contract():
    return {
        "version": 1,
        "type": "distributed",
        "global_seed": 0,
        "per_rank_batch_size": 3,
        "drop_last": False,
        "case1_prob": None,
        "dataset": {
            "version": 1,
            "type": "tests.FixedDataset",
            "num_samples": 9,
            "ordered_samples_sha256": "fixed-test-digest",
        },
    }


def _trainer_state(step: int):
    return {
        "version": train.TRAINER_STATE_VERSION,
        "augmentation_seed_version": train.AUGMENTATION_SEED_VERSION,
        "global_seed": 0,
        "world_size": 1,
        "grad_mix": 1,
        "batches_per_epoch": 3,
        "next_step": step + 1,
        "data_batches_seen": step + 1,
        "sampler_epoch": (step + 1) // 3,
        "sampler_batch_offset": (step + 1) % 3,
        "sampler_contract": _sampler_contract(),
        "rank_states": [{"rank": 0, "rng_state": train._capture_rng_state()}],
    }


def _make_stepped_state(
    optimizer_cls,
    *,
    lr=1e-4,
    weight_decay=0.0,
    multi_group=False,
    **opt_kwargs,
):
    model = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.bias.fill_(0.5)
    ema = copy.deepcopy(model)
    with torch.no_grad():
        ema.weight.fill_(4.0)
        ema.bias.fill_(0.25)
    if multi_group:
        params = [
            {"params": [model.weight], "lr": lr, "weight_decay": weight_decay},
            {"params": [model.bias], "lr": lr * 0.5, "weight_decay": 0.0},
        ]
        optimizer = optimizer_cls(params, **opt_kwargs)
    else:
        optimizer = optimizer_cls(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            **opt_kwargs,
        )
    model(torch.ones(2, 4)).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return model, ema, optimizer


class CrossVersionAdamWResumeTests(unittest.TestCase):
    def _assert_optimizer_states_match(self, live_opt, live_model, saved_opt, saved_model, *, amsgrad=False):
        expected_keys = ("step", "exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if amsgrad else ())
        for live_p, saved_p in zip(live_model.parameters(), saved_model.parameters()):
            self.assertEqual(set(live_opt.state[live_p]), set(expected_keys))
            for key in expected_keys:
                torch.testing.assert_close(
                    live_opt.state[live_p][key],
                    saved_opt.state[saved_p][key],
                    rtol=0,
                    atol=0,
                )

    def test_pytorch26_adamw_checkpoint_resumes_cleanly_on_pytorch29_adamw(self):
        saved_model, saved_ema, saved_opt = _make_stepped_state(_PyTorch26StyleAdamW)
        saved_opt_state = copy.deepcopy(saved_opt.state_dict())
        self.assertNotIn("decoupled_weight_decay", saved_opt_state["param_groups"][0])

        live_model = nn.Linear(4, 2, bias=True)
        live_ema = nn.Linear(4, 2, bias=True)
        with torch.no_grad():
            live_model.weight.fill_(1.0)
            live_model.bias.fill_(-1.0)
            live_ema.weight.fill_(2.0)
            live_ema.bias.fill_(-2.0)
        live_opt = _PyTorch29StyleAdamW(live_model.parameters(), lr=1e-4, weight_decay=0.0)
        self.assertIs(live_opt.state_dict()["param_groups"][0]["decoupled_weight_decay"], True)

        # Direct in-memory validation: adapts key without mutating input dict or copying tensors.
        snapshot = copy.deepcopy(saved_opt_state["param_groups"])
        adapted = train._validate_optimizer_state_dict(live_opt, saved_opt_state)
        self.assertIsNot(adapted, saved_opt_state)
        self.assertEqual(saved_opt_state["param_groups"], snapshot)
        self.assertNotIn("decoupled_weight_decay", saved_opt_state["param_groups"][0])
        self.assertIs(adapted["param_groups"][0]["decoupled_weight_decay"], True)
        for pid, pstate in saved_opt_state["state"].items():
            for k, v in pstate.items():
                self.assertIs(adapted["state"][pid][k], v)

        # End-to-end checkpoint load: inspect the exact state_dict received by load_state_dict.
        received = []
        orig_load = live_opt.load_state_dict

        def _spy_load(sd):
            received.append(copy.deepcopy(sd["param_groups"]))
            return orig_load(sd)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt_step_8.pth"
            torch.save(
                {
                    "step": 8,
                    "model_state_dict": saved_model.state_dict(),
                    "ema_model_state_dict": saved_ema.state_dict(),
                    "optimizer_state_dict": saved_opt_state,
                    "trainer_state": _trainer_state(8),
                },
                ckpt_path,
            )
            with mock.patch.object(live_opt, "load_state_dict", side_effect=_spy_load):
                resume_state = train.load_latest_checkpoint(
                    live_model,
                    live_ema,
                    live_opt,
                    tmpdir,
                    resume_checkpoint_step=8,
                    rank=0,
                    world_size=1,
                    grad_mix=1,
                    batches_per_epoch=3,
                    fallback_seed=0,
                    global_seed=0,
                    sampler_contract=_sampler_contract(),
                )

        self.assertEqual(resume_state["next_step"], 9)
        self.assertEqual(len(received), 1)
        self.assertIs(received[0][0]["decoupled_weight_decay"], True)
        self.assertIs(live_opt.param_groups[0]["decoupled_weight_decay"], True)
        torch.testing.assert_close(live_model.weight, saved_model.weight, rtol=0, atol=0)
        torch.testing.assert_close(live_model.bias, saved_model.bias, rtol=0, atol=0)
        torch.testing.assert_close(live_ema.weight, saved_ema.weight, rtol=0, atol=0)
        torch.testing.assert_close(live_ema.bias, saved_ema.bias, rtol=0, atol=0)
        self._assert_optimizer_states_match(live_opt, live_model, saved_opt, saved_model)

        live_model(torch.ones(2, 4)).square().mean().backward()
        live_opt.step()
        self.assertEqual(int(live_opt.state[live_model.weight]["step"].item()), 2)
        self.assertEqual(int(live_opt.state[live_model.bias]["step"].item()), 2)

    def test_pytorch29_adamw_checkpoint_resumes_cleanly_on_pytorch26_adamw(self):
        saved_model, saved_ema, saved_opt = _make_stepped_state(_PyTorch29StyleAdamW)
        saved_opt_state = copy.deepcopy(saved_opt.state_dict())
        self.assertIs(saved_opt_state["param_groups"][0]["decoupled_weight_decay"], True)

        live_model = nn.Linear(4, 2, bias=True)
        live_ema = nn.Linear(4, 2, bias=True)
        with torch.no_grad():
            live_model.weight.fill_(1.0)
            live_model.bias.fill_(-1.0)
            live_ema.weight.fill_(2.0)
            live_ema.bias.fill_(-2.0)
        live_opt = _PyTorch26StyleAdamW(live_model.parameters(), lr=1e-4, weight_decay=0.0)
        self.assertNotIn("decoupled_weight_decay", live_opt.param_groups[0])

        # Direct in-memory validation: strips key cleanly without mutating input dict or copying tensors.
        snapshot = copy.deepcopy(saved_opt_state["param_groups"])
        adapted = train._validate_optimizer_state_dict(live_opt, saved_opt_state)
        self.assertEqual(saved_opt_state["param_groups"], snapshot)
        self.assertIs(saved_opt_state["param_groups"][0]["decoupled_weight_decay"], True)
        self.assertNotIn("decoupled_weight_decay", adapted["param_groups"][0])
        for pid, pstate in saved_opt_state["state"].items():
            for k, v in pstate.items():
                self.assertIs(adapted["state"][pid][k], v)

        received = []
        orig_load = live_opt.load_state_dict

        def _spy_load(sd):
            received.append(copy.deepcopy(sd["param_groups"]))
            return orig_load(sd)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt_step_8.pth"
            torch.save(
                {
                    "step": 8,
                    "model_state_dict": saved_model.state_dict(),
                    "ema_model_state_dict": saved_ema.state_dict(),
                    "optimizer_state_dict": saved_opt_state,
                    "trainer_state": _trainer_state(8),
                },
                ckpt_path,
            )
            with mock.patch.object(live_opt, "load_state_dict", side_effect=_spy_load):
                resume_state = train.load_latest_checkpoint(
                    live_model,
                    live_ema,
                    live_opt,
                    tmpdir,
                    resume_checkpoint_step=8,
                    rank=0,
                    world_size=1,
                    grad_mix=1,
                    batches_per_epoch=3,
                    fallback_seed=0,
                    global_seed=0,
                    sampler_contract=_sampler_contract(),
                )

        self.assertEqual(resume_state["next_step"], 9)
        self.assertEqual(len(received), 1)
        self.assertNotIn("decoupled_weight_decay", received[0][0])
        self.assertNotIn("decoupled_weight_decay", live_opt.defaults)
        self.assertNotIn("decoupled_weight_decay", live_opt.param_groups[0])
        torch.testing.assert_close(live_model.weight, saved_model.weight, rtol=0, atol=0)
        torch.testing.assert_close(live_model.bias, saved_model.bias, rtol=0, atol=0)
        torch.testing.assert_close(live_ema.weight, saved_ema.weight, rtol=0, atol=0)
        torch.testing.assert_close(live_ema.bias, saved_ema.bias, rtol=0, atol=0)
        self._assert_optimizer_states_match(live_opt, live_model, saved_opt, saved_model)

        # Verify _PyTorch26StyleAdamW.step() supplies decoupled_weight_decay=True
        # during super().step() (required by PyTorch >=2.7 Adam.step()) and strips it back out.
        seen_during_step = []
        orig_adamw_step = torch.optim.AdamW.step

        def _check_29_step_key(opt_self, closure=None):
            seen_during_step.append(opt_self.param_groups[0]["decoupled_weight_decay"])
            return orig_adamw_step(opt_self, closure=closure)

        live_model(torch.ones(2, 4)).square().mean().backward()
        with mock.patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=_check_29_step_key):
            live_opt.step()
        self.assertEqual(seen_during_step, [True])
        self.assertNotIn("decoupled_weight_decay", live_opt.param_groups[0])
        self.assertEqual(int(live_opt.state[live_model.weight]["step"].item()), 2)
        self.assertEqual(int(live_opt.state[live_model.bias]["step"].item()), 2)

    def test_multi_group_and_amsgrad_cross_version_resume(self):
        saved_model, saved_ema, saved_opt = _make_stepped_state(
            _PyTorch26StyleAdamW,
            lr=1e-4,
            weight_decay=0.01,
            multi_group=True,
            amsgrad=True,
        )
        saved_opt_state = copy.deepcopy(saved_opt.state_dict())
        self.assertEqual(len(saved_opt_state["param_groups"]), 2)
        for g in saved_opt_state["param_groups"]:
            self.assertNotIn("decoupled_weight_decay", g)

        live_model = nn.Linear(4, 2, bias=True)
        live_ema = nn.Linear(4, 2, bias=True)
        live_opt = _PyTorch29StyleAdamW(
            [
                {"params": [live_model.weight], "lr": 1e-4, "weight_decay": 0.01},
                {"params": [live_model.bias], "lr": 5e-5, "weight_decay": 0.0},
            ],
            amsgrad=True,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt_step_8.pth"
            torch.save(
                {
                    "step": 8,
                    "model_state_dict": saved_model.state_dict(),
                    "ema_model_state_dict": saved_ema.state_dict(),
                    "optimizer_state_dict": saved_opt_state,
                    "trainer_state": _trainer_state(8),
                },
                ckpt_path,
            )
            resume_state = train.load_latest_checkpoint(
                live_model,
                live_ema,
                live_opt,
                tmpdir,
                resume_checkpoint_step=8,
                rank=0,
                world_size=1,
                grad_mix=1,
                batches_per_epoch=3,
                fallback_seed=0,
                global_seed=0,
                sampler_contract=_sampler_contract(),
            )

        self.assertEqual(resume_state["next_step"], 9)
        for g in live_opt.param_groups:
            self.assertIs(g["decoupled_weight_decay"], True)
            self.assertIs(g["amsgrad"], True)
        self._assert_optimizer_states_match(
            live_opt,
            live_model,
            saved_opt,
            saved_model,
            amsgrad=True,
        )
        live_model(torch.ones(2, 4)).square().mean().backward()
        live_opt.step()
        self.assertEqual(int(live_opt.state[live_model.weight]["step"].item()), 2)

        # Mismatch on group index 1 must report group 1 options differ.
        bad_group1 = copy.deepcopy(saved_opt_state)
        bad_group1["param_groups"][1]["lr"] = 9e-5
        with self.assertRaisesRegex(ValueError, r"group 1 options differ.*mismatched=\[lr:"):
            train._validate_optimizer_state_dict(live_opt, bad_group1)

    def test_mismatched_decoupled_weight_decay_rejected_end_to_end_without_mutation(self):
        saved_model, saved_ema, saved_adam = _make_stepped_state(
            _PyTorch29StyleAdam,
            decoupled_weight_decay=False,
        )
        saved_adam_state = copy.deepcopy(saved_adam.state_dict())

        live_model, live_ema, live_opt = _make_stepped_state(_PyTorch29StyleAdamW)
        with torch.no_grad():
            live_model.weight.fill_(1.0)
            live_model.bias.fill_(-1.0)
            live_ema.weight.fill_(2.0)
            live_ema.bias.fill_(-2.0)
        # Advance live_opt with distinct weights and input so step, exp_avg, and
        # exp_avg_sq all diverge from saved_adam (preventing a vacuous zero-mutation check).
        live_model(torch.full((2, 4), -2.5)).square().mean().backward()
        live_opt.step()
        live_opt.zero_grad(set_to_none=True)

        orig_model = copy.deepcopy(live_model.state_dict())
        orig_ema = copy.deepcopy(live_ema.state_dict())
        orig_opt = copy.deepcopy(live_opt.state_dict())
        for pid, st in orig_opt["state"].items():
            for key in ("step", "exp_avg", "exp_avg_sq"):
                self.assertFalse(
                    torch.equal(st[key], saved_adam_state["state"][pid][key]),
                    f"Precondition failed: live and saved optimizer {key} for param {pid} must differ",
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt_step_8.pth"
            torch.save(
                {
                    "step": 8,
                    "model_state_dict": saved_model.state_dict(),
                    "ema_model_state_dict": saved_ema.state_dict(),
                    "optimizer_state_dict": saved_adam_state,
                    "trainer_state": _trainer_state(8),
                },
                ckpt_path,
            )
            with (
                mock.patch.object(live_model, "load_state_dict", wraps=live_model.load_state_dict) as mock_model_load,
                mock.patch.object(live_ema, "load_state_dict", wraps=live_ema.load_state_dict) as mock_ema_load,
                mock.patch.object(live_opt, "load_state_dict", wraps=live_opt.load_state_dict) as mock_opt_load,
                self.assertRaisesRegex(
                    RuntimeError,
                    r"group 0 options differ.*decoupled_weight_decay",
                ),
            ):
                train.load_latest_checkpoint(
                    live_model,
                    live_ema,
                    live_opt,
                    tmpdir,
                    resume_checkpoint_step=8,
                    rank=0,
                    world_size=1,
                    grad_mix=1,
                    batches_per_epoch=3,
                    fallback_seed=0,
                    global_seed=0,
                    sampler_contract=_sampler_contract(),
                )
            mock_model_load.assert_not_called()
            mock_ema_load.assert_not_called()
            mock_opt_load.assert_not_called()

        # Zero state mutation on model, EMA, or optimizer.
        for k, v in live_model.state_dict().items():
            torch.testing.assert_close(v, orig_model[k], rtol=0, atol=0)
        for k, v in live_ema.state_dict().items():
            torch.testing.assert_close(v, orig_ema[k], rtol=0, atol=0)
        cur_opt = live_opt.state_dict()
        self.assertEqual(cur_opt["param_groups"], orig_opt["param_groups"])
        self.assertEqual(set(cur_opt["state"]), set(orig_opt["state"]))
        for pid, st in cur_opt["state"].items():
            for k, v in st.items():
                torch.testing.assert_close(v, orig_opt["state"][pid][k], rtol=0, atol=0)

    def test_adam_decoupled_false_rejected_by_adamw_and_adamw_rejected_by_adam(self):
        _, _, adamw_opt = _make_stepped_state(_PyTorch29StyleAdamW)
        _, _, adam_opt = _make_stepped_state(_PyTorch29StyleAdam, decoupled_weight_decay=False)
        _, _, adam_decoupled_opt = _make_stepped_state(_PyTorch29StyleAdam, decoupled_weight_decay=True)
        _, _, adam26_opt = _make_stepped_state(_PyTorch26StyleAdam)
        adam26_state = copy.deepcopy(adam26_opt.state_dict())
        self.assertNotIn("decoupled_weight_decay", adam26_state["param_groups"][0])

        # PyTorch 2.9 Adam (decoupled=False) -> AdamW (both 2.6-style and 2.9-style) must fail.
        for live_adamw in (
            _PyTorch29StyleAdamW(nn.Linear(4, 2).parameters(), lr=1e-4, weight_decay=0.0),
            _PyTorch26StyleAdamW(nn.Linear(4, 2).parameters(), lr=1e-4, weight_decay=0.0),
        ):
            with self.assertRaisesRegex(ValueError, r"group 0 options differ.*decoupled_weight_decay"):
                train._validate_optimizer_state_dict(live_adamw, adam_opt.state_dict())

        # PyTorch 2.9 AdamW (decoupled=True) -> Adam (both 2.6-style and 2.9 decoupled=False) must fail.
        for live_adam in (
            _PyTorch29StyleAdam(nn.Linear(4, 2).parameters(), decoupled_weight_decay=False, lr=1e-4, weight_decay=0.0),
            _PyTorch26StyleAdam(nn.Linear(4, 2).parameters(), lr=1e-4, weight_decay=0.0),
        ):
            with self.assertRaisesRegex(ValueError, r"group 0 options differ.*decoupled_weight_decay"):
                train._validate_optimizer_state_dict(live_adam, adamw_opt.state_dict())

        # PyTorch 2.6 Adam (no key -> implicit False) -> PyTorch 2.9 Adam(decoupled=False) succeeds
        # without mutating adam26_state, while -> PyTorch 2.9 Adam(decoupled=True) must fail.
        adam26_snapshot = copy.deepcopy(adam26_state["param_groups"])
        validated = train._validate_optimizer_state_dict(adam_opt, adam26_state)
        self.assertEqual(adam26_state["param_groups"], adam26_snapshot)
        self.assertIs(validated["param_groups"][0]["decoupled_weight_decay"], False)
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*decoupled_weight_decay"):
            train._validate_optimizer_state_dict(adam_decoupled_opt, adam26_state)

        # PyTorch 2.9 Adam(decoupled=False) -> PyTorch 2.6 Adam strips the key and steps cleanly.
        adam26_model = nn.Linear(4, 2)
        live_adam26 = _PyTorch26StyleAdam(adam26_model.parameters(), lr=1e-4, weight_decay=0.0)
        validated_29_to_26 = train._validate_optimizer_state_dict(live_adam26, adam_opt.state_dict())
        self.assertNotIn("decoupled_weight_decay", validated_29_to_26["param_groups"][0])
        live_adam26.load_state_dict(validated_29_to_26)
        self.assertNotIn("decoupled_weight_decay", live_adam26.defaults)
        self.assertNotIn("decoupled_weight_decay", live_adam26.param_groups[0])
        seen_adam_step = []
        orig_adam_step = torch.optim.Adam.step

        def _check_29_adam_step_key(opt_self, closure=None):
            seen_adam_step.append(opt_self.param_groups[0]["decoupled_weight_decay"])
            return orig_adam_step(opt_self, closure=closure)

        adam26_model(torch.ones(2, 4)).square().mean().backward()
        with mock.patch.object(torch.optim.Adam, "step", autospec=True, side_effect=_check_29_adam_step_key):
            live_adam26.step()
        self.assertEqual(seen_adam_step, [False])
        self.assertNotIn("decoupled_weight_decay", live_adam26.param_groups[0])
        self.assertEqual(int(live_adam26.state[adam26_model.weight]["step"].item()), 2)

        # Verify AdamW check takes precedence over Adam when AdamW subclasses Adam (PyTorch >=2.7).
        dual_opt = _DualAdamWAndAdam(nn.Linear(4, 2).parameters(), lr=1e-4, weight_decay=0.0)
        self.assertIsInstance(dual_opt, torch.optim.AdamW)
        self.assertIsInstance(dual_opt, torch.optim.Adam)
        norm_opts = train._normalize_optimizer_group_options(dual_opt, {"lr": 1e-4})
        self.assertIs(norm_opts["decoupled_weight_decay"], True)
        _, _, adamw26_opt = _make_stepped_state(_PyTorch26StyleAdamW)
        adamw26_state = copy.deepcopy(adamw26_opt.state_dict())
        adamw26_snapshot = copy.deepcopy(adamw26_state["param_groups"])
        validated_dual = train._validate_optimizer_state_dict(dual_opt, adamw26_state)
        self.assertEqual(adamw26_state["param_groups"], adamw26_snapshot)
        self.assertIs(validated_dual["param_groups"][0]["decoupled_weight_decay"], True)
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*decoupled_weight_decay"):
            train._validate_optimizer_state_dict(dual_opt, adam_opt.state_dict())

    def test_invalid_types_tensor_options_non_adam_and_real_mismatches_rejected(self):
        _, _, adamw_opt = _make_stepped_state(_PyTorch29StyleAdamW)
        base_state = copy.deepcopy(adamw_opt.state_dict())

        # Non-bool decoupled_weight_decay (int 1, None, str) must be rejected.
        for bad_val in (1, None, "true"):
            bad = copy.deepcopy(base_state)
            bad["param_groups"][0]["decoupled_weight_decay"] = bad_val
            with self.assertRaisesRegex(ValueError, r"group 0 options differ.*decoupled_weight_decay"):
                train._validate_optimizer_state_dict(adamw_opt, bad)

        # Unknown extra key must be rejected with extra=...
        extra = copy.deepcopy(base_state)
        extra["param_groups"][0]["unexpected_opt"] = True
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*extra=\['unexpected_opt'\]"):
            train._validate_optimizer_state_dict(adamw_opt, extra)

        # Missing required key (e.g. amsgrad) must be rejected with missing=...
        missing = copy.deepcopy(base_state)
        del missing["param_groups"][0]["amsgrad"]
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*missing=\['amsgrad'\]"):
            train._validate_optimizer_state_dict(adamw_opt, missing)

        # Real hyperparameter mismatch (lr / weight_decay) must be rejected with mismatched=...
        bad_lr = copy.deepcopy(base_state)
        bad_lr["param_groups"][0]["lr"] = 2e-4
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*mismatched=\[lr:"):
            train._validate_optimizer_state_dict(adamw_opt, bad_lr)

        # Tensor-valued options (scalar, multi-element, and Tensor-vs-float) must compare & format cleanly.
        diff_vec = train._describe_optimizer_option_diff(
            {"vec": torch.tensor([1.0, 2.0]), "lr": torch.tensor(1e-4)},
            {"vec": torch.tensor([1.0, 3.0]), "lr": 1e-4},
        )
        self.assertIn("lr:", diff_vec)
        self.assertIn("vec:", diff_vec)
        bad_tensor_lr = copy.deepcopy(base_state)
        bad_tensor_lr["param_groups"][0]["lr"] = torch.tensor(1e-4)
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*mismatched=\[lr:"):
            train._validate_optimizer_state_dict(adamw_opt, bad_tensor_lr)

        # Non-Adam optimizer (SGD) must NOT accept decoupled_weight_decay.
        sgd_model = nn.Linear(4, 2)
        sgd = torch.optim.SGD(sgd_model.parameters(), lr=1e-4)
        sgd_state = copy.deepcopy(sgd.state_dict())
        sgd_state["param_groups"][0]["decoupled_weight_decay"] = True
        with self.assertRaisesRegex(ValueError, r"group 0 options differ.*extra=\['decoupled_weight_decay'\]"):
            train._validate_optimizer_state_dict(sgd, sgd_state)


if __name__ == "__main__":
    unittest.main()
