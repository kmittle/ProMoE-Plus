"""Score-input ablation against the December 26 reference + gap controls."""
import unittest

import torch
import torch.nn.functional as F

from test.test_align_loss_and_no_align_2026_12_21 import load_yaml, make_batch
from test.test_corr_router_detach_inputs_2026_12_22 import tiny_model, training_step
from test.test_corr_router_norm_2026_12_26 import stem


class ScoreInputNormTests(unittest.TestCase):
    def test_only_score_input_changes_and_all_blocks_receive_gradients(self):
        for scale, depth in (("B", 6), ("L", 12)):
            with self.subTest(scale=scale):
                parent = stem(scale, False)
                name = parent.replace("_ref_delta_sigma_", "_ref_score_delta_sigma_")
                expected = load_yaml(parent)
                corr = expected[f"DiT_{scale}_config"]["corr_router_config"]
                self.assertFalse(corr["use_score_input"])
                corr["use_score_input"] = True
                self.assertEqual(load_yaml(name), expected)

                model = tiny_model(name, full_depth=True)
                self.assertEqual(len(model.moe_blocks()), depth)
                for labels in ((0, 1000, 2, 3), (1000, 1000)):
                    model.zero_grad(set_to_none=True)
                    self.assertTrue(training_step(model, labels=labels).isfinite().all())
                    for block in model.moe_blocks():
                        self.assertTrue(block.detach_inputs)
                        self.assertIsNone(block.corrector.token_proj)
                        grad = block.corrector.score_proj.weight.grad
                        self.assertIsNotNone(grad)
                        self.assertTrue(grad.isfinite().all())
                        self.assertEqual(bool(grad.count_nonzero()), labels[0] != 1000)

    def test_only_corrector_gets_normalized_scores(self):
        model = tiny_model(stem("B", False), corr_overrides={"use_score_input": True})
        block = model.moe_blocks()[0]
        _, t, _, z, _, sigma = make_batch()
        ctx = model._corr_context((z, sigma + 0.01, sigma > 0, sigma),
                                  torch.randn(len(z), block.hidden_size), t)
        tokens = torch.randn_like(ctx["reference_embed"], requires_grad=True)
        labels = torch.arange(len(z))
        raw = F.normalize(tokens.flatten(0, 1), dim=1) @ F.normalize(block.cluster_centers, dim=1).T
        projected = []
        handle = block.corrector.score_proj.register_forward_pre_hook(
            lambda _, args: projected.append(args[0])
        )
        block.set_corr_context(ctx)
        try:
            weights, indices, _ = block.compute_router(tokens, labels)
            delta = block._corr_delta
        finally:
            handle.remove()
            block.set_corr_context(None)
        self.assertEqual(len(projected), 1)
        self.assertFalse(projected[0].requires_grad)
        torch.testing.assert_close(projected[0], F.layer_norm(raw, (12,), eps=1e-6))
        values, choices = (raw + delta).topk(1, dim=1)
        torch.testing.assert_close(weights.flatten(0, 1), values)
        self.assertTrue(torch.equal(indices.flatten(0, 1), choices))
