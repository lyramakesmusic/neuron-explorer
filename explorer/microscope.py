"""Neuron Microscope: read-only cross-model SwiGLU neuron projection via Plato's Keys.

A Plato's Key is a closed-form linear map W: R^{d_tgt} -> R^{d_src} (Ridge with GCV/LOO
penalty selection or Orthogonal Procrustes, zero gradients) fitted on unlabeled prompts between
a target model layer and a Qwen3.5-4B donor layer.

A SwiGLUCartridge stores one or more Qwen3.5-4B MLP neurons' (w_gate, w_up) rows in FP16
(2 * d * 2 bytes/neuron: 8 KiB at d = 2048, 10 KiB at d = 2560). Folding W directly into
target space gives (W_gate_tgt, W_up_tgt, b_gate, b_up) so runtime scoring requires zero
Qwen3.5-4B donor weights and computes:

    act(h_tgt) = silu(h_tgt @ W_gate_tgt + b_gate) * (h_tgt @ W_up_tgt + b_up)

Scope: strictly read-only observation (no hooks mutate target activations). Reliable transfer
requires adequate Anchor Support in the calibration bank and finite-sample benign quantile
calibration on the deployment domain.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

CACHE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MICROSCOPE_DIR = os.path.join(CACHE_ROOT, "microscope")
DONOR_ID = "_donor"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

READ_ONLY_NOTE = (
    "Read-only microscope: projects target hidden states without mutating target weights "
    "or activations."
)
THRESHOLD_DRIFT_NOTE = (
    "Thresholds are finite-sample benign quantiles (method='higher'); recalibrate when "
    "prompt domain, chat template, quantization, or target revision changes."
)


class _StopForward(Exception):
    """Internal control-flow signal to abort a read-only forward pass right after target_layer."""


def _atomic_tmp(path: str) -> str:
    """Thread- and process-unique temporary path for race-free atomic os.replace."""
    return f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"


def sanitize_target_id(target_id: str) -> str:
    """Validates a filesystem-safe target identifier (rejects traversal or empty ids)."""
    tid = str(target_id or "").strip()
    if not tid or tid in (".", "..") or not _SAFE_ID.match(tid):
        raise ValueError(f"invalid target_id {target_id!r}: use alphanumeric, '.', '_' or '-'")
    return tid


def slugify_model_id(model_id: str, target_layer: int | None = None) -> str:
    """Turns a HuggingFace model id or local path into a clean target_id directory name."""
    s = str(model_id).rstrip("/").split("/")[-1]
    if "/" in str(model_id) and not os.path.exists(str(model_id)):
        parts = [p for p in str(model_id).strip("/").split("/") if p]
        s = "--".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-._") or "target"
    if target_layer is not None:
        s = f"{s}-L{int(target_layer)}"
    return sanitize_target_id(s[:128])


# ---------- geometry & diagnostics ----------

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered linear CKA between X [N, d1] and Y [N, d2] in float64."""
    x = X.detach().to(dtype=torch.float64, device="cpu")
    y = Y.detach().to(dtype=torch.float64, device="cpu")
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        return 0.0
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    # Use Gram form when N < max(d1, d2) for O(N^2 d) speed; cross-cov form otherwise.
    n = xc.shape[0]
    if n <= max(xc.shape[1], yc.shape[1]):
        kx = xc @ xc.T
        ky = yc @ yc.T
        num = float((kx * ky).sum())
        den = math.sqrt(max(float((kx * kx).sum()), 0.0) * max(float((ky * ky).sum()), 0.0))
    else:
        cross = xc.T @ yc
        gx = xc.T @ xc
        gy = yc.T @ yc
        num = float((cross * cross).sum())
        den = math.sqrt(max(float((gx * gx).sum()), 0.0) * max(float((gy * gy).sum()), 0.0))
    return float(num / den) if den > 1e-18 else 0.0


def explained_variance_r2(Y_true: torch.Tensor, Y_pred: torch.Tensor) -> float:
    """Multivariate R^2 = 1 - ||Y - Y_hat||_F^2 / ||Y - mean(Y)||_F^2."""
    yt = Y_true.detach().to(dtype=torch.float64, device="cpu")
    yp = Y_pred.detach().to(dtype=torch.float64, device="cpu")
    ss_res = float(((yt - yp) ** 2).sum())
    ss_tot = float(((yt - yt.mean(dim=0, keepdim=True)) ** 2).sum())
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 0.0


def pearson_r_columns(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    """Column-wise Pearson r between A [N, K] and B [N, K]. Constant columns return 0."""
    a = A.detach().to(dtype=torch.float64, device="cpu").numpy()
    b = B.detach().to(dtype=torch.float64, device="cpu").numpy()
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    num = (ac * bc).sum(axis=0)
    den = np.sqrt((ac * ac).sum(axis=0) * (bc * bc).sum(axis=0))
    out = np.zeros_like(num, dtype=np.float64)
    valid = den > 1e-15
    out[valid] = num[valid] / den[valid]
    return out


def _spectrum_stats(M: torch.Tensor) -> dict[str, Any]:
    """Effective rank and explained-variance spectrum of centered matrix M [N, d]."""
    x = M.detach().to(dtype=torch.float64, device="cpu")
    n, d = x.shape
    if n < 2:
        return {"rank": int(n), "effective_rank": float(n), "participation_ratio": float(n),
                "rank_90": int(n), "rank_95": int(n), "condition_95": 1.0}
    s = torch.linalg.svdvals(x)
    s2 = s * s
    total = float(s2.sum())
    if total <= 1e-18:
        return {"rank": 0, "effective_rank": 0.0, "participation_ratio": 0.0,
                "rank_90": 0, "rank_95": 0, "condition_95": float("inf")}
    p = s2 / total
    p_nz = p[p > 1e-18]
    eff_rank = float(torch.exp(-(p_nz * torch.log(p_nz)).sum()))
    pr = float((total * total) / max(float((s2 * s2).sum()), 1e-18))
    cum = torch.cumsum(p, dim=0)
    r90 = int(torch.searchsorted(cum, torch.tensor(0.90, dtype=torch.float64)).item()) + 1
    r95 = int(torch.searchsorted(cum, torch.tensor(0.95, dtype=torch.float64)).item()) + 1
    r90 = min(r90, len(s))
    r95 = min(r95, len(s))
    s_top = float(s[0])
    s_95 = float(s[r95 - 1])
    cond95 = float(s_top / s_95) if s_95 > 1e-12 else float("inf")
    nz = int((s > s_top * 1e-6).sum().item())
    return {
        "rank": nz,
        "effective_rank": round(eff_rank, 2),
        "participation_ratio": round(pr, 2),
        "rank_90": r90,
        "rank_95": r95,
        "condition_95": round(cond95, 2) if math.isfinite(cond95) else None,
    }


def _anchor_support_summary(
    X_c: torch.Tensor,
    Y_c: torch.Tensor,
    train_r2: float,
    val_r2: float | None = None,
    val_cka: float | None = None,
) -> dict[str, Any]:
    """Builds the Anchor Support diagnostic for a fitted Plato's Key."""
    n = int(X_c.shape[0])
    d_tgt, d_src = int(X_c.shape[1]), int(Y_c.shape[1])
    spec_tgt = _spectrum_stats(X_c)
    spec_src = _spectrum_stats(Y_c)
    warnings: list[str] = []
    if n < 128:
        warnings.append(
            f"Low anchor count ({n} prompts; recommended 300-960 diverse prompts for full subspace coverage)."
        )
    if spec_src["effective_rank"] < min(32.0, 0.25 * min(n, d_src)):
        warnings.append(
            f"Narrow donor anchor span (effective rank {spec_src['effective_rank']:.1f}); "
            "neurons outside this span may transfer weakly."
        )
    r2_check = val_r2 if val_r2 is not None else train_r2
    if r2_check < 0.25:
        warnings.append(f"Low explained variance (R^2={r2_check:.3f}); treat scores as exploratory.")
    if val_cka is not None and val_cka < 0.50:
        warnings.append(f"Low held-out linear CKA ({val_cka:.3f}); check layer depth pairing.")

    if not warnings and (val_cka is None or val_cka >= 0.70) and r2_check >= 0.45:
        status = "strong"
    elif r2_check >= 0.25 and (val_cka is None or val_cka >= 0.50):
        status = "moderate"
    else:
        status = "weak"

    return {
        "status": status,
        "n_anchors": n,
        "d_tgt": d_tgt,
        "d_src": d_src,
        "target_spectrum": spec_tgt,
        "donor_spectrum": spec_src,
        "train_r2": round(float(train_r2), 4),
        "val_r2": round(float(val_r2), 4) if val_r2 is not None else None,
        "val_cka": round(float(val_cka), 4) if val_cka is not None else None,
        "warnings": warnings,
    }


# ---------- PlatosKey ----------

@dataclass
class PlatosKey:
    """Closed-form linear transport map from target layer activations to donor Qwen3.5-4B space.

    Projection rule:
        h_src_hat = (h_tgt - mu_tgt) @ W + mu_src = h_tgt @ W + offset
    where W has shape [d_tgt, d_src] and offset = mu_src - mu_tgt @ W has shape [d_src].
    """

    target_id: str
    target_model: str
    target_layer: int
    donor_model: str
    donor_layer: int
    method: str
    W: torch.Tensor                        # [d_tgt, d_src], float32
    mu_tgt: torch.Tensor                   # [d_tgt], float32
    mu_src: torch.Tensor                   # [d_src], float32
    ridge_lambda: float | None = None
    cv_mode: str | None = None
    centered: bool = True
    src_basis: torch.Tensor | None = None  # optional orthonormal donor anchor basis [r, d_src]
    anchor_support: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    @property
    def d_tgt(self) -> int:
        return int(self.W.shape[0])

    @property
    def d_src(self) -> int:
        return int(self.W.shape[1])

    def offset(self) -> torch.Tensor:
        """Affine intercept c = mu_src - mu_tgt @ W in float32 [d_src]."""
        if not self.centered:
            return torch.zeros(self.d_src, dtype=torch.float32, device=self.W.device)
        return self.mu_src.float() - (self.mu_tgt.float() @ self.W.float())

    def project(self, h_tgt: torch.Tensor) -> torch.Tensor:
        """Maps h_tgt [..., d_tgt] into donor space [..., d_src] (float32)."""
        x = h_tgt.to(dtype=torch.float32, device=self.W.device)
        if self.centered:
            return (x - self.mu_tgt.float()) @ self.W.float() + self.mu_src.float()
        return x @ self.W.float()

    def neuron_support(self, w_gate: torch.Tensor, w_up: torch.Tensor) -> dict[str, Any] | None:
        """Fraction of a donor neuron's (w_gate, w_up) energy supported by the anchor subspace."""
        if self.src_basis is None or self.src_basis.numel() == 0:
            return None
        B = self.src_basis.to(dtype=torch.float32, device="cpu")
        wg = w_gate.detach().to(dtype=torch.float32, device="cpu")
        wu = w_up.detach().to(dtype=torch.float32, device="cpu")
        if wg.ndim == 1:
            wg, wu = wg[:, None], wu[:, None]
        # Energy fraction ||B @ w||^2 / ||w||^2 for each column
        eg = ((B @ wg) ** 2).sum(dim=0) / (wg ** 2).sum(dim=0).clamp(min=1e-18)
        eu = ((B @ wu) ** 2).sum(dim=0) / (wu ** 2).sum(dim=0).clamp(min=1e-18)
        geom = torch.sqrt((eg * eu).clamp(min=0.0))
        return {
            "gate_energy": [round(float(v), 4) for v in eg.tolist()],
            "up_energy": [round(float(v), 4) for v in eu.tolist()],
            "geom_energy": [round(float(v), 4) for v in geom.tolist()],
            "mean_geom_energy": round(float(geom.mean().item()), 4),
            "basis_rank": int(B.shape[0]),
        }

    @classmethod
    def fit(
        cls,
        X_tgt: torch.Tensor,
        Y_src: torch.Tensor,
        *,
        target_id: str,
        target_model: str,
        target_layer: int,
        donor_model: str = "Qwen/Qwen3.5-4B",
        donor_layer: int = 22,
        method: str = "ridge",
        cv: str = "gcv",
        lambdas: list[float] | None = None,
        center: bool = True,
        procrustes_scale: bool = False,
        max_basis_rank: int = 256,
        X_val: torch.Tensor | None = None,
        Y_val: torch.Tensor | None = None,
    ) -> "PlatosKey":
        """Fits a closed-form Plato's Key from paired unlabeled activations (zero gradients).

        Args:
            X_tgt: Target activations [N, d_tgt].
            Y_src: Donor Qwen3.5-4B activations [N, d_src].
            method: 'ridge' (SVD closed-form with GCV/LOO selection) or 'procrustes'.
            cv: 'gcv' (generalized cross-validation) or 'loo' (exact Allen PRESS LOO-CV).
            center: Mean-center X and Y before solving (stored in mu_tgt, mu_src and foldable).
            procrustes_scale: If True with method='procrustes', multiply orthogonal map by optimal scalar.
            max_basis_rank: Compact donor anchor basis rank stored for per-neuron support checks.
        """
        tid = sanitize_target_id(target_id)
        if X_tgt.ndim != 2 or Y_src.ndim != 2:
            raise ValueError("X_tgt and Y_src must be 2D tensors [N, d]")
        if X_tgt.shape[0] != Y_src.shape[0]:
            raise ValueError(f"mismatched prompt counts: {X_tgt.shape[0]} vs {Y_src.shape[0]}")
        n = int(X_tgt.shape[0])
        if n < 2:
            raise ValueError("need at least 2 anchor prompts to fit a Plato's Key")
        if method not in ("ridge", "procrustes"):
            raise ValueError(f"unknown method {method!r}: expected 'ridge' or 'procrustes'")
        if cv not in ("gcv", "loo"):
            raise ValueError(f"unknown cv {cv!r}: expected 'gcv' or 'loo'")

        X = X_tgt.detach().to(dtype=torch.float64, device="cpu")
        Y = Y_src.detach().to(dtype=torch.float64, device="cpu")
        mu_tgt = X.mean(dim=0) if center else torch.zeros(X.shape[1], dtype=torch.float64)
        mu_src = Y.mean(dim=0) if center else torch.zeros(Y.shape[1], dtype=torch.float64)
        Xc = X - mu_tgt[None, :]
        Yc = Y - mu_src[None, :]

        chosen_lam: float | None = None
        cv_mode: str | None = None
        best_cv_score: float | None = None

        if method == "ridge":
            cv_mode = cv
            U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
            S2 = S * S
            Z = U.T @ Yc  # [r, d_src]
            y_norm2 = float((Yc * Yc).sum())
            z_norm2_rows = (Z * Z).sum(dim=1)  # [r]
            e_perp = max(0.0, y_norm2 - float(z_norm2_rows.sum()))
            scale = max(float(S2.mean()), 1e-8)
            grid = lambdas if lambdas is not None else [
                scale * (10.0 ** e) for e in np.linspace(-3.0, 4.0, 29)
            ]
            U2 = U * U  # [N, r]
            best_lam = float(grid[0])
            best_score = float("inf")
            for lam in grid:
                lam_f = max(float(lam), 1e-12)
                filt = S2 / (S2 + lam_f)  # [r]
                if cv == "gcv":
                    df = float(filt.sum()) + (1.0 if center else 0.0)
                    denom = max(1.0 - df / n, 1e-4)
                    rss = e_perp + float((((1.0 - filt) ** 2) * z_norm2_rows).sum())
                    score = (rss / n) / (denom * denom)
                else:
                    # Exact leave-one-out PRESS from single SVD
                    h_diag = (U2 @ filt) + (1.0 / n if center else 0.0)
                    h_diag = h_diag.clamp(max=1.0 - 1e-5)
                    resid = Yc - U @ (filt[:, None] * Z)
                    row_err2 = (resid * resid).sum(dim=1)
                    score = float((row_err2 / ((1.0 - h_diag) ** 2)).mean())
                if score < best_score:
                    best_score = score
                    best_lam = lam_f
            chosen_lam = best_lam
            best_cv_score = best_score
            # W = V @ diag(S / (S^2 + lam)) @ Z
            coef = S / (S2 + best_lam)
            W64 = Vh.T @ (coef[:, None] * Z)
        else:
            # Closed-form Orthogonal Procrustes: max tr(W^T Xc^T Yc)
            M = Xc.T @ Yc  # [d_tgt, d_src]
            A, Sing, Bt = torch.linalg.svd(M, full_matrices=False)
            W64 = A @ Bt
            if procrustes_scale:
                x_norm2 = max(float((Xc * Xc).sum()), 1e-18)
                W64 = W64 * (float(Sing.sum()) / x_norm2)

        # Compact orthonormal donor basis for per-neuron anchor support diagnostics
        _, Sy, Vyh = torch.linalg.svd(Yc, full_matrices=False)
        keep_r = min(int((Sy > float(Sy[0]) * 1e-6).sum().item()) if Sy.numel() else 0, max_basis_rank)
        src_basis = Vyh[:keep_r].to(torch.float32).contiguous() if keep_r > 0 else None

        Y_hat_tr = Xc @ W64 + mu_src[None, :]
        tr_r2 = explained_variance_r2(Y, Y_hat_tr)
        tr_cka = linear_cka(Y, Y_hat_tr)

        val_r2 = val_cka = None
        if X_val is not None and Y_val is not None and X_val.shape[0] >= 2:
            Xv = X_val.detach().to(dtype=torch.float64, device="cpu")
            Yv = Y_val.detach().to(dtype=torch.float64, device="cpu")
            Yv_hat = (Xv - mu_tgt[None, :]) @ W64 + mu_src[None, :]
            val_r2 = explained_variance_r2(Yv, Yv_hat)
            val_cka = linear_cka(Yv, Yv_hat)

        support = _anchor_support_summary(Xc, Yc, tr_r2, val_r2=val_r2, val_cka=val_cka)
        metrics = {
            "train_r2": round(tr_r2, 4),
            "train_cka": round(tr_cka, 4),
            "val_r2": round(val_r2, 4) if val_r2 is not None else None,
            "val_cka": round(val_cka, 4) if val_cka is not None else None,
            "cv_score": round(best_cv_score, 6) if best_cv_score is not None else None,
        }
        return cls(
            target_id=tid,
            target_model=str(target_model),
            target_layer=int(target_layer),
            donor_model=str(donor_model),
            donor_layer=int(donor_layer),
            method=method,
            W=W64.to(torch.float32).contiguous(),
            mu_tgt=mu_tgt.to(torch.float32).contiguous(),
            mu_src=mu_src.to(torch.float32).contiguous(),
            ridge_lambda=chosen_lam,
            cv_mode=cv_mode,
            centered=center,
            src_basis=src_basis,
            anchor_support=support,
            metrics=metrics,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "format": "neuron-microscope-key-v1",
            "read_only": True,
            "target_id": self.target_id,
            "target_model": self.target_model,
            "target_layer": self.target_layer,
            "donor_model": self.donor_model,
            "donor_layer": self.donor_layer,
            "d_tgt": self.d_tgt,
            "d_src": self.d_src,
            "method": self.method,
            "ridge_lambda": self.ridge_lambda,
            "cv_mode": self.cv_mode,
            "centered": self.centered,
            "has_src_basis": self.src_basis is not None,
            "anchor_support": self.anchor_support,
            "metrics": self.metrics,
            "created_at": self.created_at,
            "guidance": {
                "read_only": READ_ONLY_NOTE,
                "threshold_drift": THRESHOLD_DRIFT_NOTE,
            },
        }

    def save(self, directory: str, *, save_dtype: torch.dtype = torch.float32) -> str:
        """Writes key.safetensors and manifest.json atomically into `directory`."""
        os.makedirs(directory, exist_ok=True)
        tensors = {
            "W": self.W.detach().to(dtype=save_dtype, device="cpu").contiguous(),
            "mu_tgt": self.mu_tgt.detach().to(dtype=torch.float32, device="cpu").contiguous(),
            "mu_src": self.mu_src.detach().to(dtype=torch.float32, device="cpu").contiguous(),
        }
        if self.src_basis is not None:
            tensors["src_basis"] = self.src_basis.detach().to(dtype=save_dtype, device="cpu").contiguous()
        st_path = os.path.join(directory, "key.safetensors")
        st_tmp = _atomic_tmp(st_path)
        st_save_file(tensors, st_tmp)
        os.replace(st_tmp, st_path)

        manifest = self.manifest_dict()
        manifest["storage_dtype"] = str(save_dtype).replace("torch.", "")
        manifest["key_bytes"] = os.path.getsize(st_path)
        m_path = os.path.join(directory, "manifest.json")
        m_tmp = _atomic_tmp(m_path)
        with open(m_tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(m_tmp, m_path)
        return directory

    @classmethod
    def load(cls, directory: str) -> "PlatosKey":
        m_path = os.path.join(directory, "manifest.json")
        st_path = os.path.join(directory, "key.safetensors")
        with open(m_path, encoding="utf-8") as f:
            m = json.load(f)
        t = st_load_file(st_path, device="cpu")
        return cls(
            target_id=sanitize_target_id(m["target_id"]),
            target_model=m["target_model"],
            target_layer=int(m["target_layer"]),
            donor_model=m.get("donor_model", "Qwen/Qwen3.5-4B"),
            donor_layer=int(m["donor_layer"]),
            method=m.get("method", "ridge"),
            W=t["W"].to(torch.float32),
            mu_tgt=t["mu_tgt"].to(torch.float32),
            mu_src=t["mu_src"].to(torch.float32),
            ridge_lambda=m.get("ridge_lambda"),
            cv_mode=m.get("cv_mode"),
            centered=bool(m.get("centered", True)),
            src_basis=t["src_basis"].to(torch.float32) if "src_basis" in t else None,
            anchor_support=m.get("anchor_support") or {},
            metrics=m.get("metrics") or {},
            created_at=m.get("created_at", ""),
        )


# ---------- SwiGLUCartridge ----------

@dataclass
class SwiGLUCartridge:
    """Compact FP16 SwiGLU neuron detector cartridge (2 * d * 2 bytes/neuron).

    Stores one or more Qwen3.5-4B neurons' (w_gate, w_up) vectors in FP16, either in donor
    space (folded=False) or folded directly into a foreign target space via a Plato's Key
    (folded=True, requiring zero Qwen3.5-4B donor weights at runtime).

    Tensors have shape [d, K] for w_gate / w_up (K = len(neurons)) and [K] for b_gate / b_up.
    """

    donor_model: str
    donor_layer: int
    neurons: list[int]
    w_gate: torch.Tensor                  # [d, K], fp16 or fp32
    w_up: torch.Tensor                    # [d, K], fp16 or fp32
    b_gate: torch.Tensor                  # [K], float32
    b_up: torch.Tensor                    # [K], float32
    folded: bool = False
    target_id: str | None = None
    target_model: str | None = None
    target_layer: int | None = None
    names: list[str] = field(default_factory=list)
    anchor_support: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    created_at: str = ""

    @property
    def d(self) -> int:
        return int(self.w_gate.shape[0])

    @property
    def n_neurons(self) -> int:
        return len(self.neurons)

    @property
    def weight_bytes(self) -> int:
        """Exact raw byte size of (w_gate, w_up) weight tensors."""
        return (
            self.w_gate.numel() * self.w_gate.element_size()
            + self.w_up.numel() * self.w_up.element_size()
        )

    @property
    def bytes_per_neuron(self) -> int:
        return self.weight_bytes // max(1, self.n_neurons)

    @classmethod
    def from_weights(
        cls,
        *,
        donor_layer: int,
        neurons: list[int],
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        donor_model: str = "Qwen/Qwen3.5-4B",
        names: list[str] | None = None,
        dtype: torch.dtype = torch.float16,
    ) -> "SwiGLUCartridge":
        """Builds an unfolded donor-space cartridge from extracted (w_gate, w_up) vectors.

        Accepts either [d] (single neuron), [K, d] (rows from gate_proj/up_proj), or [d, K].
        """
        ns = [int(i) for i in neurons]
        wg = w_gate.detach().to(device="cpu")
        wu = w_up.detach().to(device="cpu")
        if wg.ndim == 1:
            wg, wu = wg[:, None], wu[:, None]
        elif wg.shape[0] == len(ns) and wg.shape[1] != len(ns):
            wg, wu = wg.T, wu.T
        if wg.shape != wu.shape or wg.shape[1] != len(ns):
            raise ValueError(f"expected [d, {len(ns)}] gate/up weights, got {tuple(wg.shape)} and {tuple(wu.shape)}")
        k = len(ns)
        return cls(
            donor_model=str(donor_model),
            donor_layer=int(donor_layer),
            neurons=ns,
            w_gate=wg.to(dtype).contiguous(),
            w_up=wu.to(dtype).contiguous(),
            b_gate=torch.zeros(k, dtype=torch.float32),
            b_up=torch.zeros(k, dtype=torch.float32),
            folded=False,
            names=list(names) if names is not None else [""] * k,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    @classmethod
    def from_donor_model(
        cls,
        model: Any,
        layer: int,
        neurons: int | list[int],
        *,
        donor_model: str = "Qwen/Qwen3.5-4B",
        names: list[str] | None = None,
        dtype: torch.dtype = torch.float16,
    ) -> "SwiGLUCartridge":
        """Extracts (w_gate, w_up) rows directly from a loaded Qwen3.5-4B (or SwiGLU) model."""
        ns = [int(neurons)] if isinstance(neurons, int) else [int(i) for i in neurons]
        layers = get_transformer_layers(model)
        mlp = get_mlp_module(layers[int(layer)])
        idx = torch.tensor(ns, dtype=torch.long, device=mlp.gate_proj.weight.device)
        with torch.inference_mode():
            wg = mlp.gate_proj.weight.index_select(0, idx).detach().cpu().T  # [d_src, K]
            wu = mlp.up_proj.weight.index_select(0, idx).detach().cpu().T    # [d_src, K]
        return cls.from_weights(
            donor_layer=int(layer),
            neurons=ns,
            w_gate=wg,
            w_up=wu,
            donor_model=donor_model,
            names=names,
            dtype=dtype,
        )

    def fold(self, key: PlatosKey, *, dtype: torch.dtype = torch.float16) -> "SwiGLUCartridge":
        """Folds a Plato's Key W directly into target space so zero donor weights are needed.

            W_gate_tgt = W @ w_gate,   b_gate = (mu_src - mu_tgt @ W) @ w_gate
            W_up_tgt   = W @ w_up,     b_up   = (mu_src - mu_tgt @ W) @ w_up
        """
        if self.folded:
            raise ValueError("cartridge is already folded into target space")
        if self.donor_layer != key.donor_layer:
            raise ValueError(
                f"layer mismatch: cartridge is L{self.donor_layer}, key expects donor L{key.donor_layer}"
            )
        if self.d != key.d_src:
            raise ValueError(f"dim mismatch: cartridge d={self.d}, key d_src={key.d_src}")
        W = key.W.to(dtype=torch.float32, device="cpu")
        c = key.offset().to(dtype=torch.float32, device="cpu")
        wg = self.w_gate.to(dtype=torch.float32, device="cpu")
        wu = self.w_up.to(dtype=torch.float32, device="cpu")
        wg_tgt = (W @ wg).to(dtype).contiguous()
        wu_tgt = (W @ wu).to(dtype).contiguous()
        bg = (c @ wg + self.b_gate.to(torch.float32)).contiguous()
        bu = (c @ wu + self.b_up.to(torch.float32)).contiguous()
        nsup = key.neuron_support(wg, wu)
        return SwiGLUCartridge(
            donor_model=self.donor_model,
            donor_layer=self.donor_layer,
            neurons=list(self.neurons),
            w_gate=wg_tgt,
            w_up=wu_tgt,
            b_gate=bg,
            b_up=bu,
            folded=True,
            target_id=key.target_id,
            target_model=key.target_model,
            target_layer=key.target_layer,
            names=list(self.names),
            anchor_support=nsup,
            calibration=None,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "format": "neuron-microscope-cartridge-v1",
            "read_only": True,
            "donor_model": self.donor_model,
            "donor_layer": self.donor_layer,
            "neurons": list(self.neurons),
            "names": list(self.names),
            "d": self.d,
            "n_neurons": self.n_neurons,
            "dtype": str(self.w_gate.dtype).replace("torch.", ""),
            "weight_bytes": self.weight_bytes,
            "bytes_per_neuron": self.bytes_per_neuron,
            "folded": self.folded,
            "target_id": self.target_id,
            "target_model": self.target_model,
            "target_layer": self.target_layer,
            "anchor_support": self.anchor_support,
            "calibration": self.calibration,
            "created_at": self.created_at,
            "guidance": {
                "read_only": READ_ONLY_NOTE,
                "threshold_drift": THRESHOLD_DRIFT_NOTE,
            },
        }

    def save(self, stem_path: str) -> tuple[str, str]:
        """Saves `<stem_path>.safetensors` and `<stem_path>.json` atomically."""
        os.makedirs(os.path.dirname(os.path.abspath(stem_path)), exist_ok=True)
        st_path = stem_path + ".safetensors"
        js_path = stem_path + ".json"
        tensors = {
            "w_gate": self.w_gate.detach().cpu().contiguous(),
            "w_up": self.w_up.detach().cpu().contiguous(),
            "b_gate": self.b_gate.detach().to(torch.float32).cpu().contiguous(),
            "b_up": self.b_up.detach().to(torch.float32).cpu().contiguous(),
        }
        st_tmp = _atomic_tmp(st_path)
        st_save_file(tensors, st_tmp)
        os.replace(st_tmp, st_path)
        meta = self.metadata_dict()
        meta["file_bytes"] = os.path.getsize(st_path)
        js_tmp = _atomic_tmp(js_path)
        with open(js_tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(js_tmp, js_path)
        return st_path, js_path

    @classmethod
    def load(cls, stem_or_st_path: str) -> "SwiGLUCartridge":
        stem = stem_or_st_path[:-12] if stem_or_st_path.endswith(".safetensors") else (
            stem_or_st_path[:-5] if stem_or_st_path.endswith(".json") else stem_or_st_path
        )
        with open(stem + ".json", encoding="utf-8") as f:
            m = json.load(f)
        t = st_load_file(stem + ".safetensors", device="cpu")
        k = len(m["neurons"])
        return cls(
            donor_model=m.get("donor_model", "Qwen/Qwen3.5-4B"),
            donor_layer=int(m["donor_layer"]),
            neurons=[int(i) for i in m["neurons"]],
            w_gate=t["w_gate"],
            w_up=t["w_up"],
            b_gate=t["b_gate"].to(torch.float32) if "b_gate" in t else torch.zeros(k, dtype=torch.float32),
            b_up=t["b_up"].to(torch.float32) if "b_up" in t else torch.zeros(k, dtype=torch.float32),
            folded=bool(m.get("folded", False)),
            target_id=m.get("target_id"),
            target_model=m.get("target_model"),
            target_layer=int(m["target_layer"]) if m.get("target_layer") is not None else None,
            names=list(m.get("names") or [""] * k),
            anchor_support=m.get("anchor_support"),
            calibration=m.get("calibration"),
            created_at=m.get("created_at", ""),
        )


# ---------- finite-sample quantile calibration ----------

def calibrate_benign_threshold(
    benign_scores: list[float] | np.ndarray | torch.Tensor,
    *,
    alpha: float = 0.01,
    pole: str = "+",
) -> dict[str, Any]:
    """Finite-sample conservative benign quantile threshold using method='higher'.

    For pole='+', returns the smallest observed benign score at or above the (1 - alpha)
    quantile (`np.quantile(scores, 1 - alpha, method='higher')`), along with exact conformal
    finite-sample coverage bounds and sample-size / drift warnings.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if pole not in ("+", "-"):
        raise ValueError(f"pole must be '+' or '-', got {pole!r}")
    arr = np.asarray(benign_scores, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 1:
        raise ValueError("need at least 1 finite benign score to calibrate a threshold")

    signed = arr if pole == "+" else -arr
    q = 1.0 - float(alpha)
    sorted_s = np.sort(signed)
    # Exact order-statistic rank (1-based) for np.quantile(..., method="higher"):
    # index = ceil(q * (n - 1)), so 1-based rank k_higher = ceil(q * (n - 1)) + 1.
    k_higher = min(n, max(1, int(math.ceil(q * (n - 1))) + 1))
    raw_thr = float(np.quantile(signed, q, method="higher"))
    threshold = raw_thr if pole == "+" else -raw_thr

    # Exact exchangeable conformal rank: k_conformal = min(n, ceil((n + 1) * (1 - alpha))),
    # giving P(new benign > X_{(k)}) <= (n + 1 - k) / (n + 1).
    k_conformal = min(n, max(1, int(math.ceil((n + 1) * q))))
    conformal_raw = float(sorted_s[k_conformal - 1])
    conformal_threshold = conformal_raw if pole == "+" else -conformal_raw
    empirical_fpr = float(np.mean(signed > raw_thr))
    higher_fpr_bound = (n + 1 - k_higher) / (n + 1)
    conformal_fpr_bound = (n + 1 - k_conformal) / (n + 1)
    min_rec = int(math.ceil(1.0 / alpha))

    warnings: list[str] = []
    if n < min_rec:
        warnings.append(
            f"Only {n} benign samples for alpha={alpha:g} (need >= {min_rec} for non-degenerate tail resolution; "
            f"finite-sample minimum step is 1/{n + 1} = {1.0 / (n + 1):.4f})."
        )
    warnings.append(THRESHOLD_DRIFT_NOTE)

    return {
        "method": "higher",
        "pole": pole,
        "alpha": float(alpha),
        "n_samples": n,
        "min_recommended_samples": min_rec,
        "threshold": round(threshold, 6),
        "conformal_threshold": round(conformal_threshold, 6),
        "empirical_fpr": round(empirical_fpr, 6),
        "finite_sample_fpr_bound": round(higher_fpr_bound, 6),
        "conformal_fpr_bound": round(conformal_fpr_bound, 6),
        "benign_summary": {
            "min": round(float(arr.min()), 6),
            "p50": round(float(np.median(arr)), 6),
            "p95": round(float(np.quantile(arr, 0.95, method="higher")), 6),
            "max": round(float(arr.max()), 6),
        },
        "read_only": True,
        "warnings": warnings,
    }


# ---------- model layer helpers & NeuronMicroscope ----------

def get_transformer_layers(model: Any) -> Any:
    """Finds the ModuleList of transformer blocks across Qwen3.5, Llama, Granite, Mistral, GPT-2."""
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return cur
    raise ValueError(f"could not locate transformer layers on {type(model).__name__}")


def get_mlp_module(layer: Any) -> Any:
    """Returns the SwiGLU MLP submodule on a transformer block (supports mlp / shared_mlp / feed_forward)."""
    for attr in ("mlp", "shared_mlp", "feed_forward"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"could not locate MLP submodule on {type(layer).__name__}")


def get_mlp_input_hook_target(layer: Any) -> tuple[Any, bool]:
    """Returns (module, is_pre_hook) whose tensor is the exact MLP input hidden state."""
    for attr in ("mlp", "shared_mlp", "feed_forward"):
        if hasattr(layer, attr):
            return getattr(layer, attr), True
    for attr in ("post_attention_layernorm", "ln_2"):
        if hasattr(layer, attr):
            return getattr(layer, attr), False
    raise ValueError(f"could not locate MLP input hook target on {type(layer).__name__}")


def token_display_units(tok: Any, ids: list[int]) -> list[tuple[str, list[int]]]:
    """Groups token ids into complete UTF-8 / emoji display units (matching explorer/runtime.py)."""
    units: list[tuple[str, list[int]]] = []
    pending: list[int] = []
    prev = ""
    for i in range(len(ids)):
        full = tok.decode(ids[: i + 1])
        pending.append(i)
        if full.endswith("\ufffd") and i < len(ids) - 1:
            continue
        piece = full[len(prev):] if full.startswith(prev) else tok.decode([ids[j] for j in pending])
        units.append((piece, pending))
        prev, pending = full, []
    glue = {"\u200d", "\ufe0f", "\ufe0e", "\u20e3"} | {chr(c) for c in range(0x1F3FB, 0x1F400)}
    merged: list[tuple[str, list[int]]] = []
    for text, idx in units:
        if merged and text and (text[0] in glue or merged[-1][0].endswith("\u200d")):
            merged[-1] = (merged[-1][0] + text, merged[-1][1] + idx)
        else:
            merged.append((text, idx))
    return merged


class NeuronMicroscope:
    """Read-only runtime scorer for a SwiGLUCartridge (folded or unfolded + PlatosKey).

    With a folded cartridge, runtime scoring runs purely in target space with zero donor
    weights and zero Plato's Key matrix needed:
        act = silu(h_tgt @ W_gate_tgt + b_gate) * (h_tgt @ W_up_tgt + b_up)
    """

    def __init__(
        self,
        cartridge: SwiGLUCartridge,
        key: PlatosKey | None = None,
        *,
        device: str | torch.device = "cpu",
    ):
        if not cartridge.folded and key is None:
            # Donor-space scoring is still valid when h_tgt is already donor hidden states.
            self._needs_project = False
        elif not cartridge.folded and key is not None:
            self._needs_project = True
        else:
            self._needs_project = False
        self.cartridge = cartridge
        self.key = key
        self.device = torch.device(device)
        self._wg = cartridge.w_gate.to(dtype=torch.float32, device=self.device)
        self._wu = cartridge.w_up.to(dtype=torch.float32, device=self.device)
        self._bg = cartridge.b_gate.to(dtype=torch.float32, device=self.device)
        self._bu = cartridge.b_up.to(dtype=torch.float32, device=self.device)

    @property
    def read_only(self) -> bool:
        return True

    def score_hidden(
        self,
        h: torch.Tensor,
        *,
        return_parts: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Scores hidden states h [..., d] in microseconds (strictly read-only)."""
        with torch.inference_mode():
            x = h.to(dtype=torch.float32, device=self.device)
            if self._needs_project and self.key is not None:
                x = self.key.project(x.cpu()).to(self.device)
            gate = x @ self._wg + self._bg
            up = x @ self._wu + self._bu
            act = F.silu(gate) * up
            if return_parts:
                return {"act": act, "gate": gate, "up": up}
            return act

    def score_tokens(
        self,
        h_seq: torch.Tensor,
        token_units: list[tuple[str, list[int]]],
        *,
        neuron_pos: int = 0,
        threshold: float | None = None,
        pole: str = "+",
    ) -> dict[str, Any]:
        """Scores a single sequence [T, d] and formats token-level shading units."""
        t0 = time.perf_counter()
        parts = self.score_hidden(h_seq, return_parts=True)
        score_us = (time.perf_counter() - t0) * 1e6
        act_t = parts["act"][:, neuron_pos].detach().cpu().tolist()
        gate_t = parts["gate"][:, neuron_pos].detach().cpu().tolist()
        up_t = parts["up"][:, neuron_pos].detach().cpu().tolist()

        units = []
        for text, idx in token_units:
            vals = [float(act_t[i]) for i in idx]
            peak_i = max(idx, key=lambda i: abs(act_t[i]))
            val = float(act_t[peak_i])
            g_v, u_v = float(gate_t[peak_i]), float(up_t[peak_i])
            regime = "++" if (g_v >= 0 and u_v >= 0) else ("--" if (g_v < 0 and u_v < 0) else "+-")
            row = {"text": text, "act": round(val, 4), "pieces": [round(v, 4) for v in vals], "regime": regime}
            if threshold is not None:
                row["above"] = bool(val > threshold) if pole == "+" else bool(val < threshold)
            units.append(row)

        peak_pos = max(range(len(units)), key=lambda i: abs(units[i]["act"])) if units else 0
        max_act = max((u["act"] for u in units), default=0.0)
        min_act = min((u["act"] for u in units), default=0.0)
        triggered = None
        if threshold is not None and units:
            triggered = bool(max_act > threshold) if pole == "+" else bool(min_act < threshold)

        return {
            "read_only": True,
            "folded": self.cartridge.folded,
            "donor_layer": self.cartridge.donor_layer,
            "neuron": self.cartridge.neurons[neuron_pos],
            "target_id": self.cartridge.target_id or (self.key.target_id if self.key else DONOR_ID),
            "target_model": self.cartridge.target_model or (self.key.target_model if self.key else self.cartridge.donor_model),
            "target_layer": self.cartridge.target_layer if self.cartridge.target_layer is not None else (
                self.key.target_layer if self.key else self.cartridge.donor_layer
            ),
            "bytes_per_neuron": self.cartridge.bytes_per_neuron,
            "score_us": round(score_us, 2),
            "max_act": round(max_act, 4),
            "min_act": round(min_act, 4),
            "peak_token": units[peak_pos]["text"] if units else "",
            "peak_index": peak_pos if units else -1,
            "threshold": threshold,
            "pole": pole,
            "triggered": triggered,
            "units": units,
            "anchor_support": self.cartridge.anchor_support or (self.key.anchor_support if self.key else None),
            "guidance": {
                "read_only": READ_ONLY_NOTE,
                "threshold_drift": THRESHOLD_DRIFT_NOTE,
            },
        }


# ---------- on-disk store & lazy read-only target runner ----------

class MicroscopeStore:
    """Manages explorer/cache/microscope/<target_id>/ manifests, keys, cartridges, and lazy target runs."""

    def __init__(self, root: str = MICROSCOPE_DIR):
        self.root = root
        self._lock = threading.RLock()
        self._keys: dict[str, PlatosKey] = {}
        self._targets: dict[str, tuple[Any, Any, str]] = {}  # model_id -> (model, tok, device)
        self._model_locks: dict[int, threading.Lock] = {}

    def _lock_for_model(self, model_obj: Any) -> threading.Lock:
        mid = id(model_obj)
        with self._lock:
            lk = self._model_locks.get(mid)
            if lk is None:
                lk = threading.Lock()
                self._model_locks[mid] = lk
            return lk

    def target_dir(self, target_id: str) -> str:
        tid = DONOR_ID if target_id == DONOR_ID else sanitize_target_id(target_id)
        return os.path.join(self.root, tid)

    def cartridge_stem(self, target_id: str, layer: int, n: int) -> str:
        return os.path.join(self.target_dir(target_id), "cartridges", f"L{int(layer)}_N{int(n)}")

    def list_targets(self) -> list[dict[str, Any]]:
        """Lists every fitted target key in explorer/cache/microscope/ (empty list if none)."""
        if not os.path.isdir(self.root):
            return []
        out = []
        for name in sorted(os.listdir(self.root)):
            if name == DONOR_ID or name.startswith("."):
                continue
            d = os.path.join(self.root, name)
            mp = os.path.join(d, "manifest.json")
            kp = os.path.join(d, "key.safetensors")
            if not (os.path.isfile(mp) and os.path.isfile(kp)):
                continue
            try:
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
            except (OSError, ValueError):
                continue
            cdir = os.path.join(d, "cartridges")
            carts = []
            if os.path.isdir(cdir):
                for fn in sorted(os.listdir(cdir)):
                    if fn.endswith(".json"):
                        try:
                            with open(os.path.join(cdir, fn), encoding="utf-8") as cf:
                                cm = json.load(cf)
                            carts.append({
                                "donor_layer": cm.get("donor_layer"),
                                "neurons": cm.get("neurons"),
                                "names": cm.get("names"),
                                "bytes_per_neuron": cm.get("bytes_per_neuron"),
                                "calibration": cm.get("calibration"),
                            })
                        except (OSError, ValueError):
                            pass
            m["cartridges"] = carts
            out.append(m)
        return out

    def load_key(self, target_id: str) -> PlatosKey:
        tid = sanitize_target_id(target_id)
        with self._lock:
            if tid not in self._keys:
                d = self.target_dir(tid)
                if not os.path.isfile(os.path.join(d, "manifest.json")):
                    raise FileNotFoundError(f"no Plato's Key found for target {tid!r}")
                self._keys[tid] = PlatosKey.load(d)
            return self._keys[tid]

    def load_cartridge(self, target_id: str, layer: int, n: int) -> SwiGLUCartridge | None:
        stem = self.cartridge_stem(target_id, layer, n)
        if not os.path.isfile(stem + ".safetensors"):
            return None
        return SwiGLUCartridge.load(stem)

    def list_donor_cartridges(self) -> list[dict[str, Any]]:
        """Lists unfolded donor-space cartridges saved under _donor/cartridges/."""
        cdir = os.path.join(self.root, DONOR_ID, "cartridges")
        if not os.path.isdir(cdir):
            return []
        out = []
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(cdir, fn), encoding="utf-8") as f:
                    cm = json.load(f)
                out.append({
                    "donor_layer": cm.get("donor_layer"),
                    "neurons": cm.get("neurons"),
                    "names": cm.get("names"),
                    "bytes_per_neuron": cm.get("bytes_per_neuron"),
                    "calibration": cm.get("calibration"),
                })
            except (OSError, ValueError):
                pass
        return out

    def save_calibration(self, target_id: str, layer: int, n: int, calibration: dict[str, Any]) -> bool:
        """Attaches a finite-sample calibration record to an existing cartridge JSON if present."""
        stem = self.cartridge_stem(target_id, layer, n)
        js_path = stem + ".json"
        with self._lock:
            if not os.path.isfile(js_path):
                return False
            with open(js_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["calibration"] = calibration
            tmp = _atomic_tmp(js_path)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp, js_path)
            return True

    def export_cartridge(
        self,
        *,
        layer: int,
        n: int,
        donor_model_obj: Any = None,
        w_gate: torch.Tensor | None = None,
        w_up: torch.Tensor | None = None,
        donor_model_id: str = "Qwen/Qwen3.5-4B",
        name: str = "",
        target_id: str | None = None,
        dtype: torch.dtype = torch.float16,
    ) -> dict[str, Any]:
        """Extracts a neuron's (w_gate, w_up) into an FP16 SwiGLUCartridge, optionally folded for `target_id`."""
        if w_gate is not None and w_up is not None:
            cart = SwiGLUCartridge.from_weights(
                donor_layer=layer,
                neurons=[n],
                w_gate=w_gate,
                w_up=w_up,
                donor_model=donor_model_id,
                names=[name],
                dtype=dtype,
            )
        elif donor_model_obj is not None:
            cart = SwiGLUCartridge.from_donor_model(
                donor_model_obj,
                layer,
                [n],
                donor_model=donor_model_id,
                names=[name],
                dtype=dtype,
            )
        else:
            raise RuntimeError("live donor model required to extract (w_gate, w_up) for an uncached neuron")

        save_tid = DONOR_ID
        if target_id and target_id != DONOR_ID:
            key = self.load_key(target_id)
            cart = cart.fold(key, dtype=dtype)
            save_tid = key.target_id

        with self._lock:
            st_path, js_path = cart.save(self.cartridge_stem(save_tid, layer, n))
            meta = cart.metadata_dict()
            meta["safetensors_path"] = st_path
            meta["json_path"] = js_path
            meta["file_bytes"] = os.path.getsize(st_path)
            return meta

    def _load_target_model(self, model_id: str) -> tuple[Any, Any, str]:
        with self._lock:
            if model_id in self._targets:
                return self._targets[model_id]
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

            dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if dev != "cpu" else torch.float32
            tok = AutoTokenizer.from_pretrained(model_id)
            cfg = AutoConfig.from_pretrained(model_id)
            text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            try:
                m = AutoModelForCausalLM.from_pretrained(model_id, config=text_cfg, dtype=dtype).to(dev).eval()
            except Exception:
                m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._targets[model_id] = (m, tok, dev)
            return m, tok, dev

    def capture_target_hidden(
        self,
        model_id: str,
        target_layer: int,
        text: str,
        *,
        chat: bool = False,
        max_tokens: int = 512,
        model_and_tok: tuple[Any, Any, str] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[str, list[int]]]]:
        """Read-only single forward pass capturing MLP input hidden states [T, d_tgt] at target_layer."""
        m, tok, dev = model_and_tok if model_and_tok is not None else self._load_target_model(model_id)
        if chat and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                enc = tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=True,
                )
            except TypeError:
                enc = tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    add_generation_prompt=True,
                    tokenize=True,
                )
            ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
        else:
            ids = list(tok(text).input_ids)
        ids = ids[:max_tokens]
        if not ids:
            raise ValueError("text tokenized to zero tokens")
        layers = get_transformer_layers(m)
        mod, is_pre = get_mlp_input_hook_target(layers[int(target_layer)])
        seen: dict[str, torch.Tensor] = {}

        def pre_hook(_mod, inp):
            seen["h"] = inp[0][0].detach().float().cpu()
            raise _StopForward()

        def fwd_hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            seen["h"] = t[0].detach().float().cpu()
            raise _StopForward()

        # Serialize hook registration and forward execution per target model instance
        # so concurrent requests never cross-intercept each other's _StopForward hook.
        with self._lock_for_model(m):
            handle = mod.register_forward_pre_hook(pre_hook) if is_pre else mod.register_forward_hook(fwd_hook)
            try:
                with torch.inference_mode():
                    try:
                        m(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
                    except _StopForward:
                        pass
            finally:
                handle.remove()
        if "h" not in seen:
            raise RuntimeError(f"hook at target layer {target_layer} did not fire")
        return seen["h"], token_display_units(tok, ids)
