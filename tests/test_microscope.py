"""CPU unit and integration tests for Neuron Microscope (explorer/microscope.py,
sweep/fit_microscope.py, explorer/server.py /api/microscope/*, explorer/agent_mcp.py).

Runs purely on CPU with zero model downloads and zero GPU touch.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "explorer"))
sys.path.insert(0, os.path.join(ROOT, "sweep"))

from microscope import (  # noqa: E402
    DONOR_ID,
    MicroscopeStore,
    NeuronMicroscope,
    PlatosKey,
    SwiGLUCartridge,
    calibrate_benign_threshold,
    linear_cka,
    sanitize_target_id,
    slugify_model_id,
)
from fit_microscope import default_unlabeled_prompts, evaluate_qmd_vs_linear  # noqa: E402


class TestMicroscopeMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_ridge_gcv_and_loo_recovery(self):
        n_tr, n_val, d_tgt, d_src = 180, 48, 64, 80
        W_true = torch.randn(d_tgt, d_src) * (1.0 / np.sqrt(d_tgt))
        mu_x = torch.randn(d_tgt) * 0.5
        mu_y = torch.randn(d_src) * 0.5
        X_tr = torch.randn(n_tr, d_tgt) + mu_x
        Y_tr = (X_tr - mu_x) @ W_true + mu_y + 0.01 * torch.randn(n_tr, d_src)
        X_val = torch.randn(n_val, d_tgt) + mu_x
        Y_val = (X_val - mu_x) @ W_true + mu_y

        for cv in ("gcv", "loo"):
            key = PlatosKey.fit(
                X_tr, Y_tr,
                target_id=f"synth-{cv}",
                target_model="synth/target",
                target_layer=10,
                donor_layer=22,
                method="ridge",
                cv=cv,
                X_val=X_val,
                Y_val=Y_val,
            )
            self.assertEqual(key.method, "ridge")
            self.assertEqual(key.cv_mode, cv)
            self.assertGreater(key.metrics["val_r2"], 0.99)
            self.assertGreater(key.metrics["val_cka"], 0.99)
            self.assertEqual(key.anchor_support["status"], "strong")
            self.assertFalse(key.W.requires_grad)

    def test_procrustes_exact_orthogonal_recovery(self):
        n, d = 160, 48
        Q, _ = torch.linalg.qr(torch.randn(d, d))
        X = torch.randn(n, d) + 0.3
        Y = (X - 0.3) @ Q - 0.2
        key = PlatosKey.fit(
            X, Y,
            target_id="synth-proc",
            target_model="synth/proc",
            target_layer=8,
            donor_layer=22,
            method="procrustes",
        )
        ortho_err = float((key.W.T @ key.W - torch.eye(d)).abs().max())
        map_err = float((key.W - Q).abs().max())
        self.assertLess(ortho_err, 1e-4)
        self.assertLess(map_err, 1e-4)

    def test_folded_vs_unfolded_exact_parity_and_read_only(self):
        n, d_tgt, d_src, k = 140, 96, 128, 6
        W_true = torch.randn(d_tgt, d_src) * 0.1
        X = torch.randn(n, d_tgt) + 1.25
        Y = X @ W_true - 0.75 + 0.02 * torch.randn(n, d_src)
        key = PlatosKey.fit(
            X, Y,
            target_id="parity-tgt",
            target_model="synth/parity",
            target_layer=12,
            donor_layer=22,
            method="ridge",
            cv="gcv",
            center=True,
        )
        wg = torch.randn(d_src, k) * 0.2
        wu = torch.randn(d_src, k) * 0.2

        cart_donor = SwiGLUCartridge.from_weights(
            donor_layer=22, neurons=list(range(k)), w_gate=wg, w_up=wu, dtype=torch.float32
        )
        cart_folded_f32 = cart_donor.fold(key, dtype=torch.float32)
        cart_folded_f16 = cart_donor.fold(key, dtype=torch.float16)

        scope_unfolded = NeuronMicroscope(cart_donor, key=key)
        scope_folded_f32 = NeuronMicroscope(cart_folded_f32, key=None)
        scope_folded_f16 = NeuronMicroscope(cart_folded_f16, key=None)

        h_test = torch.randn(17, d_tgt) + 1.1
        h_before = h_test.clone()

        act_unfolded = scope_unfolded.score_hidden(h_test)
        act_f32 = scope_folded_f32.score_hidden(h_test)
        act_f16 = scope_folded_f16.score_hidden(h_test)

        # Strictly read-only: input hidden state tensor is untouched.
        self.assertTrue(torch.equal(h_test, h_before))
        self.assertTrue(scope_folded_f16.read_only)

        # Exact algebraic equivalence in FP32 (within FP32 matmul reassociation epsilon) and tight match in FP16.
        max_diff_f32 = float((act_unfolded - act_f32).abs().max())
        rel_diff_f32 = float((act_unfolded - act_f32).norm() / act_unfolded.norm().clamp(min=1e-8))
        self.assertLess(max_diff_f32, 5e-5)
        self.assertLess(rel_diff_f32, 1e-5)

        rel_diff_f16 = float((act_unfolded - act_f16).norm() / act_unfolded.norm().clamp(min=1e-8))
        self.assertLess(rel_diff_f16, 5e-3)

    def test_8kb_per_neuron_fp16_byte_budget(self):
        # Target hidden size d = 2048 -> 2 * 2048 * 2 bytes = exact 8192 bytes (8.0 KiB)/neuron
        wg_2048 = torch.randn(2048, 1)
        wu_2048 = torch.randn(2048, 1)
        c1 = SwiGLUCartridge.from_weights(donor_layer=22, neurons=[2742], w_gate=wg_2048, w_up=wu_2048, dtype=torch.float16)
        self.assertEqual(c1.weight_bytes, 8192)
        self.assertEqual(c1.bytes_per_neuron, 8192)

        # Multi-neuron bundle preserves exact 8192 bytes/neuron
        c4 = SwiGLUCartridge.from_weights(
            donor_layer=22, neurons=[1, 2, 3, 4],
            w_gate=torch.randn(2048, 4), w_up=torch.randn(2048, 4), dtype=torch.float16,
        )
        self.assertEqual(c4.weight_bytes, 4 * 8192)
        self.assertEqual(c4.bytes_per_neuron, 8192)

        # Donor Qwen3.5-4B hidden size d = 2560 -> exact 10240 bytes (10.0 KiB)/neuron
        c_donor = SwiGLUCartridge.from_weights(
            donor_layer=22, neurons=[2742],
            w_gate=torch.randn(2560), w_up=torch.randn(2560), dtype=torch.float16,
        )
        self.assertEqual(c_donor.bytes_per_neuron, 10240)

    def test_anchor_support_in_span_vs_out_of_span(self):
        # Build a rank-4 anchor subspace inside R^32 -> weak support warning + exact neuron_support separation
        d = 32
        B, _ = torch.linalg.qr(torch.randn(d, d))
        coords = torch.randn(24, 4)
        X = coords @ B[:, :4].T
        Y = coords @ B[:, :4].T
        key = PlatosKey.fit(X, Y, target_id="lowrank", target_model="m/low", target_layer=4, donor_layer=22)
        self.assertIn(key.anchor_support["status"], ("weak", "moderate"))
        self.assertTrue(any("Low anchor count" in w for w in key.anchor_support["warnings"]))

        # Neuron aligned with anchor span vs neuron strictly orthogonal to anchor span
        sup_in = key.neuron_support(B[:, 0], B[:, 1])
        sup_out = key.neuron_support(B[:, 10], B[:, 11])
        self.assertGreater(sup_in["mean_geom_energy"], 0.99)
        self.assertLess(sup_out["mean_geom_energy"], 1e-4)

    def test_safetensors_roundtrip_and_sanitization(self):
        X = torch.randn(64, 32)
        Y = torch.randn(64, 40)
        key = PlatosKey.fit(X, Y, target_id="rt-target_v1.0", target_model="org/model", target_layer=6, donor_layer=22)
        cart_donor = SwiGLUCartridge.from_weights(
            donor_layer=22, neurons=[2742], w_gate=torch.randn(40), w_up=torch.randn(40), names=["test neuron"]
        )
        cart_folded = cart_donor.fold(key, dtype=torch.float16)
        cart_folded.calibration = calibrate_benign_threshold(np.linspace(-1.0, 2.0, 120), alpha=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            kdir = os.path.join(tmp, key.target_id)
            key.save(kdir)
            key2 = PlatosKey.load(kdir)
            self.assertTrue(torch.allclose(key.W, key2.W))
            self.assertTrue(torch.allclose(key.mu_tgt, key2.mu_tgt))
            self.assertTrue(torch.allclose(key.mu_src, key2.mu_src))
            self.assertEqual(key2.target_model, "org/model")

            stem = os.path.join(kdir, "cartridges", "L22_N2742")
            cart_folded.save(stem)
            cart2 = SwiGLUCartridge.load(stem)
            self.assertTrue(cart2.folded)
            self.assertEqual(cart2.neurons, [2742])
            self.assertEqual(cart2.names, ["test neuron"])
            self.assertEqual(cart2.calibration["method"], "higher")
            self.assertTrue(torch.equal(cart_folded.w_gate, cart2.w_gate))
            self.assertTrue(torch.equal(cart_folded.w_up, cart2.w_up))
            self.assertTrue(torch.allclose(cart_folded.b_gate, cart2.b_gate))

        for bad in ("", "..", "../escape", "a/b", ".hidden"):
            with self.assertRaises(ValueError):
                sanitize_target_id(bad)
        self.assertEqual(slugify_model_id("HuggingFaceTB/SmolLM2-1.7B-Instruct", 16), "HuggingFaceTB--SmolLM2-1.7B-Instruct-L16")

    def test_finite_sample_quantile_calibration_higher(self):
        rng = np.random.default_rng(7)
        benign = rng.normal(0.0, 1.0, size=200)
        cal_pos = calibrate_benign_threshold(benign, alpha=0.05, pole="+")
        expected_pos = float(np.quantile(benign, 0.95, method="higher"))
        self.assertEqual(cal_pos["method"], "higher")
        self.assertAlmostEqual(cal_pos["threshold"], expected_pos, places=5)
        self.assertLessEqual(cal_pos["empirical_fpr"], 0.05 + 1e-9)
        self.assertGreaterEqual(cal_pos["conformal_threshold"], cal_pos["threshold"] - 1e-6)
        self.assertTrue(cal_pos["read_only"])

        cal_neg = calibrate_benign_threshold(benign, alpha=0.05, pole="-")
        expected_neg = -float(np.quantile(-benign, 0.95, method="higher"))
        self.assertAlmostEqual(cal_neg["threshold"], expected_neg, places=5)

        # Small sample warning when n < ceil(1/alpha)
        cal_small = calibrate_benign_threshold([0.1, 0.2, 0.5, 0.9], alpha=0.01)
        self.assertTrue(any("Only 4 benign samples" in w for w in cal_small["warnings"]))

        # Exact order-statistic conformal bounds ([A1]):
        # n=99, alpha=0.01 -> rank 99 (sample max), exact tail bound = 1/100 = 0.01
        cal_99 = calibrate_benign_threshold(np.arange(1, 100, dtype=float), alpha=0.01)
        self.assertAlmostEqual(cal_99["conformal_fpr_bound"], 0.01, places=6)
        self.assertAlmostEqual(cal_99["finite_sample_fpr_bound"], 0.01, places=6)
        # n=40, alpha=0.05 -> conformal rank 39, exact bound = 2/41
        cal_40 = calibrate_benign_threshold(np.arange(1, 41, dtype=float), alpha=0.05)
        self.assertAlmostEqual(cal_40["conformal_fpr_bound"], 2.0 / 41.0, places=6)

    def test_qmd_vs_linear_eval_helper(self):
        torch.manual_seed(0)
        d_tgt, d_src, k = 32, 32, 16
        Q, _ = torch.linalg.qr(torch.randn(d_tgt, d_src))
        X_tr = torch.randn(160, d_tgt)
        Y_tr = X_tr @ Q
        X_val = torch.randn(64, d_tgt)
        Y_val = X_val @ Q
        key = PlatosKey.fit(X_tr, Y_tr, target_id="qmd-eval", target_model="m/q", target_layer=5, donor_layer=22)
        wg = torch.randn(d_src, k)
        wu = torch.randn(d_src, k)
        ev = evaluate_qmd_vs_linear(key, X_tr, Y_tr, X_val, Y_val, wg, wu, list(range(k)))
        self.assertGreater(ev["qmd_swiglu_pearson_r"]["median"], 0.99)
        # Nonlinear SwiGLU product silu(g)*u beats single linear pre-activation u on zero-mean Gaussian inputs.
        self.assertGreater(ev["qmd_swiglu_pearson_r"]["median"], ev["linear_up_only_pearson_r"]["median"])
        self.assertEqual(len(default_unlabeled_prompts(320)), 320)

    def test_from_donor_model_and_hook_capture_exact(self):
        # Tiny pure-PyTorch SwiGLU transformer block verifying exact hook capture == manual MLP activation.
        class _TinyMLP(torch.nn.Module):
            def __init__(self, d, inter):
                super().__init__()
                self.gate_proj = torch.nn.Linear(d, inter, bias=False)
                self.up_proj = torch.nn.Linear(d, inter, bias=False)
                self.down_proj = torch.nn.Linear(inter, d, bias=False)

            def forward(self, x):
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _TinyLayer(torch.nn.Module):
            def __init__(self, d, inter):
                super().__init__()
                self.mlp = _TinyMLP(d, inter)

            def forward(self, x):
                return x + self.mlp(x)

        class _TinyLM(torch.nn.Module):
            def __init__(self, vocab=32, d=24, inter=48):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, d)
                self.layers = torch.nn.ModuleList([_TinyLayer(d, inter), _TinyLayer(d, inter), _TinyLayer(d, inter)])
                self.tail_called = False

            def forward(self, input_ids, use_cache=False):
                h = self.embed(input_ids)
                for idx, lay in enumerate(self.layers):
                    if idx == 2:
                        self.tail_called = True
                    h = lay(h)
                return h

        class _FakeTok:
            def __call__(self, text):
                toks = [1 + (ord(c) % 30) for c in text]
                return type("Enc", (), {"input_ids": toks})()

            def decode(self, ids):
                return "".join(chr(65 + (i % 26)) for i in ids)

        lm = _TinyLM().eval()
        tok = _FakeTok()
        cart = SwiGLUCartridge.from_donor_model(lm, layer=1, neurons=[5], dtype=torch.float32)
        store = MicroscopeStore()
        h_cap, units = store.capture_target_hidden("tiny", 1, "hello", model_and_tok=(lm, tok, "cpu"))
        # Early-stop must skip layers after target_layer (and lm_head)
        self.assertFalse(lm.tail_called)
        scope = NeuronMicroscope(cart)
        res = scope.score_tokens(h_cap, units)

        # Ground truth directly from layer 1 MLP gate_proj & up_proj
        ids = torch.tensor([tok("hello").input_ids])
        with torch.inference_mode():
            h_in = lm.layers[0](lm.embed(ids))[0]
            mlp1 = lm.layers[1].mlp
            gt = (F.silu(mlp1.gate_proj(h_in)) * mlp1.up_proj(h_in))[:, 5]
        got = torch.tensor([u["act"] for u in res["units"]])
        self.assertLess(float((gt - got).abs().max()), 1e-3)

    def test_concurrent_capture_target_hidden_and_empty_tokens(self):
        import threading
        import time

        class _SlowMLP(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.gate_proj = torch.nn.Linear(d, d, bias=False)
                self.up_proj = torch.nn.Linear(d, d, bias=False)

            def forward(self, x):
                return x

        class _SlowLayer(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.mlp = _SlowMLP(d)

            def forward(self, x):
                time.sleep(0.03)
                return self.mlp(x)

        class _SharedLM(torch.nn.Module):
            def __init__(self, d=12):
                super().__init__()
                self.embed = torch.nn.Embedding(64, d)
                self.layers = torch.nn.ModuleList([_SlowLayer(d), _SlowLayer(d)])

            def forward(self, input_ids, use_cache=False):
                h = self.embed(input_ids)
                for lay in self.layers:
                    h = lay(h)
                return h

        class _Tok:
            def __call__(self, text):
                toks = [1 + (ord(c) % 60) for c in text]
                return type("Enc", (), {"input_ids": toks})()

            def decode(self, ids):
                return "".join(chr(65 + (i % 26)) for i in ids)

        lm = _SharedLM().eval()
        tok = _Tok()
        store = MicroscopeStore()

        # Empty-token input must raise clean ValueError (never FloatTensor embedding crash).
        with self.assertRaises(ValueError):
            store.capture_target_hidden("shared", 1, "", model_and_tok=(lm, tok, "cpu"))

        # Baseline sequential references
        h_a_ref, _ = store.capture_target_hidden("shared", 1, "abcd", model_and_tok=(lm, tok, "cpu"))
        h_b_ref, _ = store.capture_target_hidden("shared", 1, "abcdefgh", model_and_tok=(lm, tok, "cpu"))
        self.assertEqual(tuple(h_a_ref.shape), (4, 12))
        self.assertEqual(tuple(h_b_ref.shape), (8, 12))

        # 2-thread barrier concurrency test on the exact same shared target model
        barrier = threading.Barrier(2)
        results: dict[str, torch.Tensor] = {}
        errors: list[tuple[str, Exception]] = []

        def worker(tag: str, txt: str):
            try:
                barrier.wait(timeout=5)
                h, units = store.capture_target_hidden("shared", 1, txt, model_and_tok=(lm, tok, "cpu"))
                results[tag] = h
                self.assertEqual(len(units), len(txt))
            except Exception as e:
                errors.append((tag, e))

        t1 = threading.Thread(target=worker, args=("A", "abcd"))
        t2 = threading.Thread(target=worker, args=("B", "abcdefgh"))
        t1.start(); t2.start()
        t1.join(timeout=10); t2.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertTrue(torch.equal(results["A"], h_a_ref))
        self.assertTrue(torch.equal(results["B"], h_b_ref))
        # Zero leaked forward pre-hooks on the shared layer MLP
        self.assertEqual(len(lm.layers[1].mlp._forward_pre_hooks), 0)


class TestServerAndMCPIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load explorer/server.py with EXPLORER_NO_MODEL=1 and mocked AutoConfig so tests need zero HF downloads.
        os.environ["EXPLORER_NO_MODEL"] = "1"

        class _FakeTextCfg:
            num_hidden_layers = 32
            hidden_size = 2560
            intermediate_size = 9216
            layer_types = ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(32)]
            num_attention_heads = 16
            num_key_value_heads = 4
            linear_num_key_heads = 16
            linear_num_value_heads = 32

        class _FakeCfg:
            def get_text_config(self):
                return _FakeTextCfg()

        with mock.patch("transformers.AutoConfig.from_pretrained", return_value=_FakeCfg()):
            if "server" in sys.modules:
                cls.server = importlib.reload(sys.modules["server"])
            else:
                cls.server = importlib.import_module("server")

        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.server.app, base_url=f"http://127.0.0.1:{cls.server.PORT}")

    def test_empty_microscope_store_is_graceful(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig = self.server.microscope_store
            self.server.microscope_store = MicroscopeStore(os.path.join(tmp, "microscope"))
            try:
                r = self.client.get("/api/microscope/targets")
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertFalse(body["ready"])
                self.assertEqual(body["targets"], [])
                self.assertTrue(body["read_only"])
            finally:
                self.server.microscope_store = orig

    def test_local_only_middleware_preserved(self):
        r = self.client.get("/api/microscope/targets", headers={"host": "evil.example:8791"})
        self.assertEqual(r.status_code, 403)

    def test_server_input_validation_and_bounds(self):
        torch.manual_seed(7)
        d_tgt, d_src = 16, 20
        X = torch.randn(24, d_tgt)
        Y = torch.randn(24, d_src)
        key = PlatosKey.fit(X, Y, target_id="val-tgt", target_model="m/val", target_layer=4, donor_layer=22)
        cart_folded = SwiGLUCartridge.from_weights(
            donor_layer=22, neurons=[5], w_gate=torch.randn(d_src), w_up=torch.randn(d_src), dtype=torch.float16
        ).fold(key, dtype=torch.float16)

        with tempfile.TemporaryDirectory() as tmp:
            store = MicroscopeStore(os.path.join(tmp, "microscope"))
            key.save(store.target_dir("val-tgt"))
            cart_folded.save(store.cartridge_stem("val-tgt", 22, 5))
            orig = self.server.microscope_store
            self.server.microscope_store = store
            try:
                # Traversal target_id on /export MUST fail 400 up front (before rt.ensure_loaded / 503!)
                r = self.client.post("/api/microscope/export", json={"layer": 22, "n": 5, "target_id": "../../etc/passwd"})
                self.assertEqual(r.status_code, 400)

                # Invalid JSON, non-dict JSON, missing fields, non-int / bool layer -> 400
                r = self.client.post("/api/microscope/export", content=b"{bad json", headers={"content-type": "application/json"})
                self.assertEqual(r.status_code, 400)
                for bad_body in ({}, {"layer": "abc", "n": 5}, {"layer": True, "n": 5}, {"layer": 99, "n": 5}):
                    for ep in ("/api/microscope/export", "/api/microscope/score", "/api/microscope/calibrate"):
                        rr = self.client.post(ep, json=bad_body)
                        self.assertEqual(rr.status_code, 400, f"{ep} {bad_body} -> {rr.status_code}")

                # Layer mismatch on /export -> 400 (even with EXPLORER_NO_MODEL=1)
                r = self.client.post("/api/microscope/export", json={"layer": 10, "n": 5, "target_id": "val-tgt"})
                self.assertEqual(r.status_code, 400)

                # /score: NaN/Inf threshold, 3D/empty/non-numeric/NaN/wrong-dim/oversize hidden, oversize text -> 400
                bad_scores = [
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[0.0] * d_tgt], "threshold": "NaN"},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[0.0] * d_tgt], "threshold": "inf"},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[[0.0] * d_tgt]]},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": []},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [["bad"] * d_tgt]},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[float("nan")] + [0.0] * (d_tgt - 1)]},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[0.0] * (d_tgt - 3)]},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "hidden": [[0.0] * d_tgt] * (self.server.MICROSCOPE_MAX_HIDDEN_TOKENS + 1)},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "text": "x" * (self.server.MICROSCOPE_MAX_TEXT_CHARS + 1)},
                    {"layer": 22, "n": 5, "target_id": "../../etc/passwd", "hidden": [[0.0] * d_tgt]},
                ]
                for payload in bad_scores:
                    # Use json.dumps(allow_nan=True) for NaN test; FastAPI receives raw JSON
                    raw = json.dumps(payload, allow_nan=True)
                    rr = self.client.post("/api/microscope/score", content=raw.encode(), headers={"content-type": "application/json"})
                    self.assertEqual(rr.status_code, 400, f"score {payload.keys()} -> {rr.status_code} {rr.text}")

                # /calibrate: NaN alpha, out-of-range alpha, empty/oversize scores, oversize texts -> 400
                bad_cals = [
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "scores": [0.1, 0.2], "alpha": "NaN"},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "scores": [0.1, 0.2], "alpha": 1.5},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "scores": []},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "scores": [0.1] * (self.server.MICROSCOPE_MAX_CALIBRATE_SCORES + 1)},
                    {"layer": 22, "n": 5, "target_id": "val-tgt", "texts": ["hi"] * (self.server.MICROSCOPE_MAX_CALIBRATE_TEXTS + 1)},
                    {"layer": 22, "n": 5, "target_id": "../../etc/passwd", "scores": [0.1, 0.2]},
                ]
                for payload in bad_cals:
                    rr = self.client.post("/api/microscope/calibrate", json=payload)
                    self.assertEqual(rr.status_code, 400, f"cal {payload.keys()} -> {rr.status_code} {rr.text}")
            finally:
                self.server.microscope_store = orig

    def test_populated_export_calibrate_score_and_mcp_tools(self):
        torch.manual_seed(123)
        d_tgt, d_src = 2048, 2560
        # Fit a compact synthetic Plato's Key on low-rank data so test completes in <1s on CPU
        X = torch.randn(48, d_tgt) * 0.2
        W_small = torch.randn(d_tgt, d_src) * (1.0 / np.sqrt(d_tgt))
        Y = X @ W_small + 0.01 * torch.randn(48, d_src)
        key = PlatosKey.fit(
            X, Y,
            target_id="demo-2048-L16",
            target_model="demo/model-2048",
            target_layer=16,
            donor_layer=22,
            method="ridge",
            cv="gcv",
            max_basis_rank=32,
        )
        # Save key + an unfolded donor cartridge (simulating a previously exported Qwen3.5-4B neuron)
        with tempfile.TemporaryDirectory() as tmp:
            store = MicroscopeStore(os.path.join(tmp, "microscope"))
            key.save(store.target_dir(key.target_id), save_dtype=torch.float16)
            donor_cart = SwiGLUCartridge.from_weights(
                donor_layer=22,
                neurons=[2742],
                w_gate=torch.randn(d_src) * 0.2,
                w_up=torch.randn(d_src) * 0.2,
                names=["demo feature"],
                dtype=torch.float16,
            )
            donor_cart.save(store.cartridge_stem(DONOR_ID, 22, 2742))

            orig = self.server.microscope_store
            self.server.microscope_store = store
            try:
                # 1. GET /api/microscope/targets
                r_tgt = self.client.get("/api/microscope/targets")
                self.assertEqual(r_tgt.status_code, 200)
                j_tgt = r_tgt.json()
                self.assertTrue(j_tgt["ready"])
                self.assertEqual(len(j_tgt["targets"]), 1)
                self.assertEqual(j_tgt["targets"][0]["target_id"], "demo-2048-L16")

                # 2. POST /api/microscope/export folds donor cartridge into target space with ZERO live donor weights!
                r_exp = self.client.post("/api/microscope/export", json={"layer": 22, "n": 2742, "target_id": "demo-2048-L16"})
                self.assertEqual(r_exp.status_code, 200, r_exp.text)
                j_exp = r_exp.json()
                self.assertTrue(j_exp["folded"])
                self.assertEqual(j_exp["bytes_per_neuron"], 8192)
                self.assertTrue(j_exp["read_only"])

                # Layer mismatch -> clean 400
                r_bad_layer = self.client.post("/api/microscope/export", json={"layer": 10, "n": 0, "target_id": "demo-2048-L16"})
                self.assertIn(r_bad_layer.status_code, (400, 503))

                # 3. POST /api/microscope/calibrate from benign scores (method='higher')
                benign_scores = np.linspace(-0.5, 1.5, 100).tolist()
                r_cal = self.client.post("/api/microscope/calibrate", json={
                    "layer": 22, "n": 2742, "target_id": "demo-2048-L16",
                    "scores": benign_scores, "alpha": 0.05, "pole": "+", "save": True,
                })
                self.assertEqual(r_cal.status_code, 200, r_cal.text)
                j_cal = r_cal.json()
                self.assertEqual(j_cal["method"], "higher")
                self.assertTrue(j_cal["saved"])
                self.assertTrue(j_cal["read_only"])

                # 4. POST /api/microscope/score with hidden states (zero donor weights, uses saved folded cartridge + threshold!)
                h_seq = (torch.randn(5, d_tgt) * 0.5).tolist()
                r_sc = self.client.post("/api/microscope/score", json={
                    "layer": 22, "n": 2742, "target_id": "demo-2048-L16",
                    "hidden": h_seq, "tokens": ["The", " quick", " brown", " fox", "."],
                })
                self.assertEqual(r_sc.status_code, 200, r_sc.text)
                j_sc = r_sc.json()
                self.assertTrue(j_sc["read_only"])
                self.assertTrue(j_sc["folded"])
                self.assertEqual(j_sc["bytes_per_neuron"], 8192)
                self.assertEqual(len(j_sc["units"]), 5)
                self.assertAlmostEqual(j_sc["threshold"], j_cal["threshold"], places=5)
                self.assertIsInstance(j_sc["triggered"], bool)

                # 5. Verify MCP tools schema & call() wiring without spawning a subprocess
                # Read agent_mcp module without entering its `for line in sys.stdin:` main loop
                with mock.patch.object(sys, "stdin", []):
                    if "agent_mcp" in sys.modules:
                        mcp = importlib.reload(sys.modules["agent_mcp"])
                    else:
                        mcp = importlib.import_module("agent_mcp")

                tool_names = {t["name"] for t in mcp.TOOLS}
                for req_tool in (
                    "microscope_list_targets",
                    "microscope_export_cartridge",
                    "microscope_score_text",
                    "microscope_calibrate_threshold",
                ):
                    self.assertIn(req_tool, tool_names)
                open_tab = next(t for t in mcp.TOOLS if t["name"] == "open_tab")
                self.assertIn("microscope", open_tab["inputSchema"]["properties"]["tab"]["enum"])

                # Route mcp.get / mcp.post straight to TestClient to verify exact request/response wiring
                def _fake_get(path, **q):
                    resp = self.client.get(path, params=q)
                    resp.raise_for_status()
                    return resp.json()

                def _fake_post(path, body, timeout=60):
                    resp = self.client.post(path, json=body)
                    resp.raise_for_status()
                    return resp.json()

                with mock.patch.object(mcp, "get", side_effect=_fake_get), mock.patch.object(mcp, "post", side_effect=_fake_post):
                    out_list = mcp.call("microscope_list_targets", {})
                    self.assertTrue(out_list["ready"])
                    out_exp = mcp.call("microscope_export_cartridge", {"layer": 22, "n": 2742, "target_id": "demo-2048-L16"})
                    self.assertEqual(out_exp["bytes_per_neuron"], 8192)
                    out_cal = mcp.call("microscope_calibrate_threshold", {
                        "layer": 22, "n": 2742, "target_id": "demo-2048-L16", "scores": benign_scores, "alpha": 0.05
                    })
                    self.assertEqual(out_cal["method"], "higher")
                    out_sc = mcp.call("microscope_score_text", {
                        "layer": 22, "n": 2742, "target_id": "demo-2048-L16",
                        "hidden": h_seq, "tokens": ["a", "b", "c", "d", "e"],
                    })
                    self.assertEqual(len(out_sc["units"]), 5)
            finally:
                self.server.microscope_store = orig


if __name__ == "__main__":
    unittest.main()
