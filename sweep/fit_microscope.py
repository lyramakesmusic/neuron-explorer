"""Fit a read-only Neuron Microscope (Plato's Key + optional folded SwiGLU cartridges).

Collects paired MLP-input hidden states on unlabeled prompts from a donor Qwen3.5-4B layer and
any HuggingFace target model layer (loaded one at a time to keep RAM low), fits a closed-form
Plato's Key (Ridge with GCV/LOO selection or Orthogonal Procrustes; zero gradients), evaluates
held-out linear CKA, R^2, and SwiGLU QMD Pearson r against linear baselines, and saves the key
and optional folded FP16 cartridges into explorer/cache/microscope/<target_id>/.

    python sweep/fit_microscope.py --target Qwen/Qwen3.5-0.8B --donor-layer 22
    python sweep/fit_microscope.py --target HuggingFaceTB/SmolLM2-1.7B-Instruct \\
        --donor-layer 22 --prompts prompts.json --prompts-n 480 --neurons 2742,8949

Prompts may be a JSON list of strings, a JSONL file with a `text` or `prompt` field, or
omitted to use a built-in diverse unlabeled prompt bank across domains and languages.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "explorer"))
from microscope import (  # noqa: E402
    MICROSCOPE_DIR,
    NeuronMicroscope,
    PlatosKey,
    SwiGLUCartridge,
    _StopForward,
    calibrate_benign_threshold,
    get_mlp_input_hook_target,
    get_mlp_module,
    get_transformer_layers,
    pearson_r_columns,
    slugify_model_id,
)

# Diverse unlabeled calibration seed templates spanning narrative, technical, code, math,
# structured lists, dialogue, science, history, and Chinese prose so the anchor span covers
# broad semantic and syntactic directions without external datasets.
_TOPICS = [
    ("river valleys and medieval trade tolls", "history"),
    ("sorting algorithms and merge-sort recursion", "code"),
    ("mitochondrial ATP synthesis and glycolysis", "biology"),
    ("sourdough fermentation and oven spring", "cooking"),
    ("quarterly operating budgets and audit controls", "finance"),
    ("plate tectonics, subduction zones, and earthquakes", "geology"),
    ("baroque counterpoint and string quartets", "music"),
    ("orbital mechanics and Hohmann transfer windows", "astronomy"),
    ("municipal transit schedules and fare capping", "civics"),
    ("compiler register allocation and liveness graphs", "systems"),
    ("botanical pollination and alpine wildflowers", "ecology"),
    ("ceramic glazes, kiln reduction, and stoneware", "craft"),
    ("cryptographic hash functions and Merkle proofs", "security"),
    ("coastal lighthouse lenses and maritime foghorns", "maritime"),
    ("statistical hypothesis testing and confidence intervals", "math"),
    ("urban tree canopies and summer heat islands", "climate"),
    ("film editing rhythm and foley sound design", "cinema"),
    ("bridge truss geometry and wind flutter damping", "engineering"),
    ("comparative phonology and vowel harmony", "linguistics"),
    ("tea oxidation, water temperature, and steeping time", "tea"),
    ("distributed consensus and leader election timeouts", "distributed"),
    ("freshwater wetlands and migratory bird stopovers", "wildlife"),
    ("typeface kerning, optical sizes, and grid layouts", "design"),
    ("telescope adaptive optics and atmospheric seeing", "optics"),
    ("public library cataloging and interlibrary loans", "archives"),
    ("lithium-ion separator chemistry and thermal runaway", "energy"),
    ("chess endgames, opposition, and passed pawns", "games"),
    ("soil mycorrhizae and nitrogen-fixing legumes", "agriculture"),
    ("bicycle wheel truing and spoke tension balance", "mechanics"),
    ("glacier mass balance and seasonal albedo feedback", "cryosphere"),
]

_FRAMES = [
    "Explain the main physical or structural mechanism behind {topic} in two clear sentences.",
    "Write a concise troubleshooting checklist for someone encountering an unexpected failure related to {topic}.",
    "Compare two contrasting historical or technical approaches to {topic}, highlighting the core tradeoff.",
    "Summarize a brief dialogue where two practitioners disagree politely about {topic}.",
    "List three measurable quantities that engineers or researchers track when studying {topic}.",
    "Describe a concrete everyday scene where {topic} makes an immediate, visible difference.",
    "Draft a short opening paragraph of a textbook chapter introducing {topic} to undergraduates.",
    "Identify one common misconception about {topic} and explain why careful measurement refutes it.",
    "Provide a compact JSON-like summary of key terms, inputs, and outputs associated with {topic}.",
    "In plain prose without jargon, answer a curious teenager asking how {topic} actually works.",
    "Give a skeptical reviewer's sharpest empirical question about a new claim involving {topic}.",
    "请用简洁准确的中文解释与“{topic}”相关的核心原理与常见误区。",
    "def inspect_{idx}(items):\n    # Inspect records related to {topic}\n    out = [x for x in items if x is not None]\n    return len(out), out[:3]",
    "Notes on {topic}: first verify baseline measurements, then isolate one variable at a time before drawing conclusions.",
    "What changes first when boundary conditions shift dramatically in a system governed by {topic}?",
    "Outline a three-step laboratory or field observation protocol designed to test {topic}.",
]


def default_unlabeled_prompts(n: int) -> list[str]:
    """Deterministic diverse unlabeled prompt bank (up to 480 prompts, cycles cleanly if larger)."""
    bank: list[str] = []
    idx = 0
    for fi, frame in enumerate(_FRAMES):
        for ti, (topic, _dom) in enumerate(_TOPICS):
            bank.append(frame.format(topic=topic, idx=idx))
            idx += 1
            if len(bank) >= n:
                return bank[:n]
    # If caller requests > len(bank), extend deterministically with numbered prompt variants.
    extra = []
    while len(bank) + len(extra) < n:
        base = bank[len(extra) % len(bank)]
        k = len(bank) + len(extra)
        extra.append(f"Case #{k}: {base}")
    return (bank + extra)[:n]


def load_prompts(path: str | None, n: int) -> list[str]:
    if not path:
        return default_unlabeled_prompts(n)
    with open(path, encoding="utf-8") as f:
        raw = f.read().strip()
    if raw.startswith("["):
        items = json.loads(raw)
        out = [x if isinstance(x, str) else (x.get("text") or x.get("prompt") or "") for x in items]
    else:
        out = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                out.append(obj if isinstance(obj, str) else (obj.get("text") or obj.get("prompt") or ""))
            except ValueError:
                out.append(line)
    out = [s for s in out if s]
    return out[:n]


def load_causal_lm(model_id: str, device: str, dtype: torch.dtype):
    """Loads any HuggingFace causal LM (including Qwen3.5 conditional-generation configs) read-only."""
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, config=text_cfg, dtype=dtype, attn_implementation="eager"
        ).to(device).eval()
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def capture_mlp_inputs(
    model: Any,
    tok: Any,
    layer_idx: int,
    prompts: list[str],
    *,
    device: str,
    max_len: int = 128,
    pool: str = "last",
    progress_every: int = 64,
) -> torch.Tensor:
    """Collects [N, d] MLP-input hidden states at `layer_idx` (read-only early-stop hook)."""
    layers = get_transformer_layers(model)
    mod, is_pre = get_mlp_input_hook_target(layers[int(layer_idx)])
    seen: dict[str, torch.Tensor] = {}

    def pre_hook(_mod, inp):
        seen["h"] = inp[0][0].detach().float().cpu()
        raise _StopForward()

    def fwd_hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        seen["h"] = t[0].detach().float().cpu()
        raise _StopForward()

    handle = mod.register_forward_pre_hook(pre_hook) if is_pre else mod.register_forward_hook(fwd_hook)
    rows = []
    t_start = time.perf_counter()
    try:
        with torch.inference_mode():
            for i, text in enumerate(prompts, 1):
                ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len).input_ids
                if ids.numel() == 0:
                    raise ValueError(f"prompt #{i} tokenized to zero tokens")
                ids = ids.to(dtype=torch.long, device=device)
                try:
                    model(input_ids=ids, use_cache=False)
                except _StopForward:
                    pass
                h = seen.pop("h")  # [T, d]
                if pool == "mean":
                    vec = h[1:].mean(dim=0) if h.shape[0] > 1 else h[0]
                else:
                    vec = h[-1]
                rows.append(vec)
                if progress_every and (i % progress_every == 0 or i == len(prompts)):
                    print(f"    captured {i}/{len(prompts)} prompts ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        handle.remove()
    return torch.stack(rows, dim=0)  # [N, d]


def evaluate_qmd_vs_linear(
    key: PlatosKey,
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    neuron_indices: list[int],
) -> dict[str, Any]:
    """Evaluates held-out SwiGLU QMD Pearson r against linear pre-activation and direct Ridge probe."""
    wg = w_gate.to(dtype=torch.float32, device="cpu")  # [d_src, K]
    wu = w_up.to(dtype=torch.float32, device="cpu")    # [d_src, K]

    with torch.inference_mode():
        # Ground-truth donor SwiGLU activations on train and held-out validation splits
        a_train_true = F.silu(Y_train.float() @ wg) * (Y_train.float() @ wu)
        a_val_true = F.silu(Y_val.float() @ wg) * (Y_val.float() @ wu)

        # Zero-label folded SwiGLU QMD prediction in target space
        cart_donor = SwiGLUCartridge.from_weights(
            donor_layer=key.donor_layer,
            neurons=neuron_indices,
            w_gate=wg,
            w_up=wu,
            donor_model=key.donor_model,
            dtype=torch.float32,
        )
        cart_folded = cart_donor.fold(key, dtype=torch.float16)
        scope = NeuronMicroscope(cart_folded)
        parts_val = scope.score_hidden(X_val, return_parts=True)
        a_val_qmd = parts_val["act"]
        a_val_lin_up = parts_val["up"]
        a_val_lin_gate = parts_val["gate"]

        # Direct linear Ridge baseline fitted from X_train directly to donor SwiGLU targets a_train_true
        Xc = X_train.double() - X_train.double().mean(dim=0, keepdim=True)
        ac = a_train_true.double() - a_train_true.double().mean(dim=0, keepdim=True)
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        lam = float(key.ridge_lambda) if key.ridge_lambda is not None else float((S * S).mean())
        W_lin = Vh.T @ ((S / (S * S + max(lam, 1e-12)))[:, None] * (U.T @ ac))
        a_val_direct_ridge = (
            (X_val.double() - X_train.double().mean(dim=0, keepdim=True)) @ W_lin
            + a_train_true.double().mean(dim=0, keepdim=True)
        ).float()

    r_qmd = pearson_r_columns(a_val_true, a_val_qmd)
    r_up = pearson_r_columns(a_val_true, a_val_lin_up)
    r_gate = pearson_r_columns(a_val_true, a_val_lin_gate)
    r_ridge = pearson_r_columns(a_val_true, a_val_direct_ridge)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "p25": round(float(np.quantile(arr, 0.25)), 4),
            "p75": round(float(np.quantile(arr, 0.75)), 4),
            "frac_ge_0p5": round(float(np.mean(arr >= 0.5)), 4),
            "frac_ge_0p7": round(float(np.mean(arr >= 0.7)), 4),
        }

    return {
        "n_eval_neurons": len(neuron_indices),
        "n_val_prompts": int(X_val.shape[0]),
        "qmd_swiglu_pearson_r": _stats(r_qmd),
        "linear_up_only_pearson_r": _stats(r_up),
        "linear_gate_only_pearson_r": _stats(r_gate),
        "direct_linear_ridge_probe_r": _stats(r_ridge),
        "qmd_minus_linear_up_median": round(float(np.median(r_qmd) - np.median(r_up)), 4),
        "qmd_minus_direct_ridge_median": round(float(np.median(r_qmd) - np.median(r_ridge)), 4),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fit a read-only Plato's Key and SwiGLU Microscope cartridges.")
    ap.add_argument("--donor", default=os.environ.get("EXPLORER_MODEL", "Qwen/Qwen3.5-4B"),
                    help="Donor Qwen3.5-4B model id or local path")
    ap.add_argument("--target", required=True, help="Target HuggingFace model id or local path")
    ap.add_argument("--donor-layer", type=int, default=22, help="Donor MLP layer index (default: 22)")
    ap.add_argument("--target-layer", type=int, default=None,
                    help="Target MLP layer index (default: relative depth match to donor-layer)")
    ap.add_argument("--target-id", default=None, help="Cache folder id under explorer/cache/microscope/")
    ap.add_argument("--out", default=None, help="Output directory (default: explorer/cache/microscope/<target_id>)")
    ap.add_argument("--prompts", default=None, help="Optional JSON/JSONL file of unlabeled prompts")
    ap.add_argument("--prompts-n", type=int, default=320, help="Number of unlabeled prompts (default: 320)")
    ap.add_argument("--val-frac", type=float, default=0.2, help="Held-out validation fraction (default: 0.2)")
    ap.add_argument("--max-len", type=int, default=128, help="Max tokens per prompt (default: 128)")
    ap.add_argument("--pool", choices=["last", "mean"], default="last", help="Token pooling per prompt")
    ap.add_argument("--method", choices=["ridge", "procrustes"], default="ridge", help="Closed-form alignment method")
    ap.add_argument("--cv", choices=["gcv", "loo"], default="gcv", help="Ridge penalty selector (gcv or loo)")
    ap.add_argument("--no-center", action="store_true", help="Disable mean centering before solving")
    ap.add_argument("--procrustes-scale", action="store_true", help="Apply optimal isotropic scale to Procrustes")
    ap.add_argument("--eval-neurons", type=int, default=256, help="Number of donor neurons for held-out QMD eval")
    ap.add_argument("--neurons", default="", help="Optional comma-separated donor neuron indices to export as cartridges")
    ap.add_argument("--calibrate-alpha", type=float, default=0.01,
                    help="Benign quantile alpha attached to exported cartridges (default: 0.01)")
    ap.add_argument("--key-dtype", choices=["float32", "float16"], default="float32",
                    help="Storage dtype for key.safetensors (cartridges are always FP16)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--dtype", choices=["bfloat16", "float32", "float16"], default=None,
                    help="Forward pass dtype (default: float32 on cpu, bfloat16 on cuda/mps)")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic split and neuron-sample seed")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    a = parse_args(argv)
    t0 = time.perf_counter()
    dtype_name = a.dtype or ("float32" if a.device == "cpu" else "bfloat16")
    fwd_dtype = getattr(torch, dtype_name)

    prompts = load_prompts(a.prompts, a.prompts_n)
    if len(prompts) < 10:
        raise ValueError(f"need at least 10 prompts for train/val split, got {len(prompts)}")

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(prompts))
    n_val = max(4, min(len(prompts) - 6, int(round(len(prompts) * a.val_frac))))
    val_idx = sorted(int(i) for i in perm[:n_val])
    tr_idx = sorted(int(i) for i in perm[n_val:])

    explicit_neurons = [int(x.strip()) for x in a.neurons.split(",") if x.strip()]

    # 1. Capture donor Qwen3.5-4B activations and extract (w_gate, w_up) for eval + export neurons
    print(f"[1/4] loading donor {a.donor} on {a.device} ({dtype_name})...", flush=True)
    donor_m, donor_tok = load_causal_lm(a.donor, a.device, fwd_dtype)
    donor_layers = get_transformer_layers(donor_m)
    n_donor_layers = len(donor_layers)
    if not (0 <= a.donor_layer < n_donor_layers):
        raise ValueError(f"donor_layer {a.donor_layer} out of range [0, {n_donor_layers})")

    print(f"[1/4] capturing {len(prompts)} prompts at donor L{a.donor_layer}...", flush=True)
    Y_all = capture_mlp_inputs(donor_m, donor_tok, a.donor_layer, prompts, device=a.device, max_len=a.max_len, pool=a.pool)

    mlp_donor = get_mlp_module(donor_layers[a.donor_layer])
    n_inter = int(mlp_donor.gate_proj.weight.shape[0])
    sample_k = min(a.eval_neurons, n_inter)
    eval_neurons = sorted(set(explicit_neurons) | set(int(i) for i in rng.choice(n_inter, size=sample_k, replace=False)))
    eval_idx_t = torch.tensor(eval_neurons, dtype=torch.long, device=mlp_donor.gate_proj.weight.device)
    with torch.inference_mode():
        wg_eval = mlp_donor.gate_proj.weight.index_select(0, eval_idx_t).detach().float().cpu().T  # [d_src, K]
        wu_eval = mlp_donor.up_proj.weight.index_select(0, eval_idx_t).detach().float().cpu().T

    export_weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if explicit_neurons:
        pos_map = {n: i for i, n in enumerate(eval_neurons)}
        for n in explicit_neurons:
            i = pos_map[n]
            export_weights[n] = (wg_eval[:, i].clone(), wu_eval[:, i].clone())

    del donor_m, donor_tok, donor_layers, mlp_donor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Capture target model activations at target_layer
    print(f"[2/4] loading target {a.target} on {a.device} ({dtype_name})...", flush=True)
    tgt_m, tgt_tok = load_causal_lm(a.target, a.device, fwd_dtype)
    tgt_layers = get_transformer_layers(tgt_m)
    n_tgt_layers = len(tgt_layers)
    target_layer = a.target_layer if a.target_layer is not None else int(
        round(a.donor_layer * (n_tgt_layers - 1) / max(1, n_donor_layers - 1))
    )
    if not (0 <= target_layer < n_tgt_layers):
        raise ValueError(f"target_layer {target_layer} out of range [0, {n_tgt_layers})")

    print(f"[2/4] capturing {len(prompts)} prompts at target L{target_layer}/{n_tgt_layers - 1}...", flush=True)
    X_all = capture_mlp_inputs(tgt_m, tgt_tok, target_layer, prompts, device=a.device, max_len=a.max_len, pool=a.pool)

    del tgt_m, tgt_tok, tgt_layers
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Closed-form Plato's Key fit + held-out CKA, R^2, and SwiGLU QMD vs linear comparison
    target_id = a.target_id or slugify_model_id(a.target, target_layer)
    out_dir = a.out or os.path.join(MICROSCOPE_DIR, target_id)

    X_tr, Y_tr = X_all[tr_idx], Y_all[tr_idx]
    X_val, Y_val = X_all[val_idx], Y_all[val_idx]

    print(f"[3/4] fitting {a.method} ({a.cv}) Plato's Key on {len(tr_idx)} train / {len(val_idx)} val prompts...", flush=True)
    key = PlatosKey.fit(
        X_tr,
        Y_tr,
        target_id=target_id,
        target_model=a.target,
        target_layer=target_layer,
        donor_model=a.donor,
        donor_layer=a.donor_layer,
        method=a.method,
        cv=a.cv,
        center=not a.no_center,
        procrustes_scale=a.procrustes_scale,
        X_val=X_val,
        Y_val=Y_val,
    )

    qmd_eval = evaluate_qmd_vs_linear(key, X_tr, Y_tr, X_val, Y_val, wg_eval, wu_eval, eval_neurons)
    key.metrics["qmd_eval"] = qmd_eval
    key.metrics["pool"] = a.pool
    key.metrics["n_train_prompts"] = len(tr_idx)
    key.metrics["n_val_prompts"] = len(val_idx)
    key.metrics["fit_wall_seconds"] = round(time.perf_counter() - t0, 2)

    key.save(out_dir, save_dtype=getattr(torch, a.key_dtype))

    # 4. Optional folded FP16 cartridge export + benign quantile calibration
    exported = []
    for n in explicit_neurons:
        wg_n, wu_n = export_weights[n]
        cart = SwiGLUCartridge.from_weights(
            donor_layer=a.donor_layer,
            neurons=[n],
            w_gate=wg_n,
            w_up=wu_n,
            donor_model=a.donor,
            dtype=torch.float16,
        ).fold(key, dtype=torch.float16)
        scope = NeuronMicroscope(cart)
        val_scores = scope.score_hidden(X_val)[:, 0].cpu().numpy()
        cart.calibration = calibrate_benign_threshold(val_scores, alpha=a.calibrate_alpha, pole="+")
        stem = os.path.join(out_dir, "cartridges", f"L{a.donor_layer}_N{n}")
        st_path, _ = cart.save(stem)
        exported.append({
            "neuron": n,
            "path": st_path,
            "bytes_per_neuron": cart.bytes_per_neuron,
            "threshold": cart.calibration["threshold"],
        })

    print(
        f"[4/4] saved {out_dir} | method={key.method} val_CKA={key.metrics['val_cka']} "
        f"val_R2={key.metrics['val_r2']} QMD_r_med={qmd_eval['qmd_swiglu_pearson_r']['median']} "
        f"lin_up_r_med={qmd_eval['linear_up_only_pearson_r']['median']} "
        f"direct_ridge_r_med={qmd_eval['direct_linear_ridge_probe_r']['median']} "
        f"anchor_support={key.anchor_support['status']} ({key.metrics['fit_wall_seconds']}s)",
        flush=True,
    )
    return {
        "out_dir": out_dir,
        "manifest": key.manifest_dict(),
        "exported_cartridges": exported,
    }


if __name__ == "__main__":
    main()
