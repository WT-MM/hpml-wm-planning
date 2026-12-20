"""CPU checks of real PyTorch paths, using tiny synthetic models, not benchmark data."""
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from torch import nn
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "install requirements-local.txt for PyTorch integration checks")
class IntegratedTorchTests(unittest.TestCase):
    def test_variant_reuse_is_bound_to_each_world_model(self):
        with patch.dict(os.environ, {"HPML_W": "/unused-by-this-synthetic-test"}):
            from bench.systems import planbench as pb

        class TinyAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = 2
                self.norm = nn.LayerNorm(8)
                self.to_qkv = nn.Linear(8, 24, bias=False)
                self.to_out = nn.Linear(8, 8)
                self.dropout = nn.Dropout(0)
                frames = torch.arange(12) // 4
                self.register_buffer("bias", (frames[:, None] >= frames[None, :])[None, None])

        def make_world_model(seed):
            torch.manual_seed(seed)
            wm = nn.Module()
            wm.predictor = nn.Module()
            wm.predictor.pos_embedding = nn.Parameter(torch.randn(1, 12, 8))
            wm.predictor.dropout = nn.Dropout(0)
            transformer = wm.predictor.transformer = nn.Module()
            transformer.layers = nn.ModuleList([
                nn.ModuleList([TinyAttention(), nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 8), nn.GELU())])
                for _ in range(2)
            ])
            transformer.norm = nn.LayerNorm(8)
            return wm.eval()

        # Exercise the real Variant context manager without requiring the external DINO-WM package.
        models_module, vit_module = types.ModuleType("models"), types.ModuleType("models.vit")
        models_module.vit = vit_module
        vit_module.Attention = TinyAttention
        first, second = make_world_model(41), make_world_model(42)
        frames = torch.randn(2, 3, 4, 8)
        expected = [pb.ReusePredict(wm)(frames) for wm in (first, second)]
        self.assertFalse(torch.allclose(expected[0], expected[1]))

        with patch.dict(sys.modules, {"models": models_module, "models.vit": vit_module}), \
                patch.object(pb.Variant, "_reuse", type(pb.Variant._reuse)()), \
                patch.object(torch, "compile", side_effect=lambda fn, **kwargs: fn) as compile_fn:
            for variant in ("cache_sdpa_reuse", "cache_sdpa_unmasked_reuse", "fp16_reuse_compile"):
                with self.subTest(variant=variant):
                    with pb.Variant(first, variant):
                        first_cached = first.predict
                        first.predict.reset()
                        torch.testing.assert_close(first.predict(frames), expected[0])
                    with pb.Variant(second, variant):
                        self.assertIsNot(second.predict, first_cached)
                        self.assertIs(second.predict.pred, second.predictor)
                        second.predict.reset()
                        torch.testing.assert_close(second.predict(frames), expected[1])
                    with pb.Variant(first, variant):
                        self.assertIs(first.predict, first_cached)
                        first.predict.reset()
                        torch.testing.assert_close(first.predict(frames), expected[0])
            # Each model compiles its grow and slide functions once, including after re-entry.
            self.assertEqual(compile_fn.call_count, 4)

    def test_unmasked_factory_and_masked_reference_agree(self):
        with patch.dict(os.environ, {"HPML_W": "/unused-by-this-synthetic-test"}):
            from bench.systems import planbench as pb
        from bench.probes import probe_phase0
        from bench.planner import specplan_eval
        torch.manual_seed(12)
        layers = []
        for _ in range(3):
            attn = nn.Module()
            attn.heads = 2
            attn.norm = nn.LayerNorm(8)
            attn.to_qkv = nn.Linear(8, 24, bias=False)
            attn.to_out = nn.Linear(8, 8)
            attn.dropout = nn.Dropout(0)
            attn.eval()
            layers.append((attn, nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 8), nn.GELU())))
        wm = types.SimpleNamespace(predictor=types.SimpleNamespace(
            transformer=types.SimpleNamespace(layers=layers, norm=nn.LayerNorm(8))))
        x = torch.randn(2, 12, 8)
        frames = torch.arange(12) // 4
        mask = (frames[:, None] >= frames[None, :])[None, None]
        expected = pb.ReusePredict(wm)._slide(x, mask, 4)
        for factory in [probe_phase0.make_unmasked_reuse, specplan_eval.make_unmasked_reuse]:
            predictor = factory(pb, wm)
            self.assertIsInstance(predictor, pb.UnmaskedReusePredict)
            torch.testing.assert_close(predictor._slide(x, mask, 4), expected, rtol=1e-5, atol=1e-6)

    def test_reference_scores_match_dense_and_preserve_reference(self):
        from bench.planner import specplan_models as sm
        torch.manual_seed(23)
        model = sm.RefBasisG(d_v=4, d_p=2, d_a=3, grid=2, rank=2, hidden=8, n_blocks=1).eval()
        z0, zr = torch.randn(1, 4, 4), torch.randn(1, 4, 4)
        p0, pr = torch.randn(1, 2), torch.randn(1, 2)
        mu = torch.randn(1, 3)
        actions = torch.cat([mu, torch.randn(5, 3)])
        goal = torch.randn(18)
        scores, basis, coeff = model.score_candidates(z0, p0, zr, pr, mu, goal, actions)
        ref = sm.pack_latent(zr[0], pr[0])
        dense = ((ref[None] + coeff @ basis - goal[None]) ** 2).sum(-1)
        torch.testing.assert_close(scores, dense, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(coeff[0], torch.zeros(2), rtol=0, atol=0)
        torch.testing.assert_close(scores[0], ((ref-goal)**2).sum())
        hybrid = sm.OnlineRidgeBuffer()
        torch.testing.assert_close(hybrid.score_hybrid(model, z0, p0, zr, pr, mu[0], goal, actions), scores)

    def test_lowrank_training_loss_and_gradients_match_dense(self):
        from bench.planner import specplan_models as sm
        torch.manual_seed(31)
        basis = torch.randn(2, 3, 11, requires_grad=True)
        coeff = torch.randn(2, 5, 3, requires_grad=True)
        target = torch.randn(2, 5, 11)
        loss, _ = sm.lowrank_mse_loss(basis, coeff, target, normalize_scale=False)
        dense = ((coeff @ basis - target)**2).sum(-1).mean()
        torch.testing.assert_close(loss, dense)
        grad = torch.autograd.grad(loss, (basis, coeff), retain_graph=True)
        expected = torch.autograd.grad(dense, (basis, coeff))
        for a, b in zip(grad, expected):
            torch.testing.assert_close(a, b)
