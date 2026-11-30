"""KPSA atlas: which neurons the next-token loss at a token depends on most, read off the forward pass.

KPSA (Kernelized Parameter Sensitivity Atlas, https://arxiv.org/abs/2610.12737) ranks neurons by the squared gradient
norm of the parameters each one owns (row n of gate_proj and up_proj, column n of down_proj) for the loss of the next
token, normalized over all 32 x 9216 MLP neurons into a profile. This script measures exact profiles on web-text
contexts and stores them in an atlas over k-means prototypes of a query embedding: the final hidden state at the token,
joined with the next token's embedding. The explorer then reads every token's profile from the atlas with one matrix
product on the forward pass it already runs, instead of one backward pass per token.

A neuron's gradients are sums over positions, so one backward pass gives every context of a batch:
||dL/dW_gate[n]||^2 = d_n^T (X X^T) d_n, with X the MLP inputs and d_n the gradient at the neuron's gate output (the
same for up_proj), and ||dL/dW_down[:, n]||^2 = a_n^T (G G^T) a_n, with a_n the neuron's activation and G the gradient
at the MLP output.

    uv run python sweep/kpsa_atlas.py --contexts 30000 --check 500 --out explorer/cache/kpsa_atlas.pt

Writes atlas [L*N, prototypes] (float16), prototypes [prototypes, 2 * hidden], bandwidth_sq and mean (the mean profile
over the contexts). --check k measures exact profiles on k held-out contexts and prints how much of each one's
top-0.1% sensitivity the atlas and the mean profile pick up.
"""
import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def web_contexts(tok, n, seed, min_len=8, max_len=256):
    """n contexts from fineweb-edu, one per document, each a document prefix of random length; its last token is the
    target the loss is taken on."""
    from datasets import load_dataset
    rng, out = random.Random(seed), []
    for d in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).shuffle(seed=seed):
        ids = tok(d["text"], add_special_tokens=False).input_ids
        if len(ids) >= min_len:
            out.append(ids[:rng.randint(min_len, min(max_len, len(ids)))])
        if len(out) >= n:
            return out
    return out


def batches(ctxs, tokens_per_batch):
    """Indices of contexts in length-sorted batches of about tokens_per_batch tokens (little padding). The linear
    attention layers pad every row to a multiple of 64 tokens, so contexts are counted at that length."""
    order = sorted(range(len(ctxs)), key=lambda i: len(ctxs[i]))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * -(-len(ctxs[i]) // 64) * 64 > tokens_per_batch:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


class Sensitivity:
    """Exact per-context profiles of the next-token loss, one backward pass per batch, and the query embeddings."""

    def __init__(self, model):
        self.model, self.lm = model, model.model.language_model
        self.store = None
        for i, layer in enumerate(self.lm.layers):
            mlp = layer.mlp
            mlp.gate_proj.register_forward_hook(self._save(i, "gate", "x"))
            mlp.up_proj.register_forward_hook(self._save(i, "up"))
            mlp.down_proj.register_forward_hook(self._save(i, "out", "a"))

    def _save(self, i, out_key, in_key=None):
        def hook(mod, inp, out):
            if self.store is not None:
                self.store.setdefault(i, {})[out_key] = out
                if in_key:
                    self.store[i][in_key] = inp[0].detach()
        return hook

    def _run(self, ctxs, grad):
        T = max(map(len, ctxs))
        dev = self.lm.embed_tokens.weight.device
        # right padding: causal layers keep every real token blind to the pads after it, so no mask is needed
        ids = torch.tensor([c + [0] * (T - len(c)) for c in ctxs], device=dev)
        rows = torch.arange(len(ctxs), device=dev)
        last = torch.tensor([len(c) - 1 for c in ctxs], device=dev)
        h = self.lm(input_ids=ids, use_cache=False).last_hidden_state[rows, last - 1]  # final hidden before the target
        target = ids[rows, last]
        z = torch.cat([F.normalize(h.float(), dim=-1),
                       F.normalize(self.lm.embed_tokens.weight[target].float(), dim=-1)], -1) / math.sqrt(2)
        if not grad:
            return z.detach(), None
        loss = F.cross_entropy(self.model.lm_head(h).float(), target, reduction="sum")
        return z.detach(), loss

    @torch.no_grad()
    def queries(self, ctxs):
        return self._run(ctxs, grad=False)[0]

    def profiles(self, ctxs):
        """Query embeddings [B, 2 * hidden] and profiles [B, L * N] (float32, each summing to 1)."""
        self.store = {}
        try:
            with torch.enable_grad():
                z, loss = self._run(ctxs, grad=True)
                keys = [(i, k) for i in sorted(self.store) for k in ("gate", "up", "out")]
                grads = dict(zip(keys, torch.autograd.grad(loss, [self.store[i][k] for i, k in keys])))
            energy = []
            for i in sorted(self.store):
                s = self.store[i]
                x, a, g = s["x"].float(), s["a"].float(), grads[i, "out"].float()
                gram_x, gram_g = x @ x.transpose(1, 2), g @ g.transpose(1, 2)
                e = (a * (gram_g @ a)).sum(1)
                for k in ("gate", "up"):
                    d = grads[i, k].float()
                    e += (d * (gram_x @ d)).sum(1)
                energy.append(e)
        finally:
            self.store = None
        energy = torch.cat(energy, 1)
        return z, energy / energy.sum(1, keepdim=True).clamp_min(1e-30)


def kmeans(x, k, seed, iters=30):
    """Lloyd's k-means with k-means++ seeding."""
    g = torch.Generator().manual_seed(seed)
    c = [x[int(torch.randint(len(x), (1,), generator=g))]]
    d2 = (x - c[0]).square().sum(1)
    for _ in range(1, k):
        c.append(x[int(torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=g))])
        d2 = torch.minimum(d2, (x - c[-1]).square().sum(1))
    c = torch.stack(c)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(1)
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).float()[:, None]
        c = torch.where(counts > 0, sums / counts.clamp_min(1), c)
    return c


def responses(z, prototypes, bandwidth_sq):
    """The atlas's weights for queries z: RBF responses to the prototypes, max-subtracted and L2-normalized per row."""
    log_r = -torch.cdist(z, prototypes).square() / (2 * bandwidth_sq)
    return F.normalize(torch.exp(log_r - log_r.max(1, keepdim=True).values), dim=1)


def topk_capture(est, exact, k):
    """Share of each context's exact top-k energy held by the k neurons the estimate ranks highest."""
    return exact.gather(1, est.topk(k, dim=1).indices).sum(1) / exact.topk(k, dim=1).values.sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--contexts", type=int, default=30000)
    ap.add_argument("--prototypes", type=int, default=512)
    ap.add_argument("--bandwidth", type=float, default=0.05, help="fraction of the root median distance between queries")
    ap.add_argument("--tokens-per-batch", type=int, default=1024, help="about 13 GB of activations at 1024")
    ap.add_argument("--check", type=int, default=0, help="held-out contexts for the capture check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="explorer/cache/kpsa_atlas.pt")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    model.model.visual = None
    sens = Sensitivity(model)
    ctxs = web_contexts(tok, a.contexts + a.check, a.seed)
    held, ctxs = ctxs[:a.check], ctxs[a.check:]
    print(f"{len(ctxs)} contexts, {sum(map(len, ctxs))} tokens", flush=True)

    t0 = time.time()
    z = torch.zeros(len(ctxs), 2 * model.config.text_config.hidden_size, device="cuda")
    for b in batches(ctxs, 4 * a.tokens_per_batch):
        z[b] = sens.queries([ctxs[i] for i in b])
    sample = z[torch.randperm(len(z), generator=torch.Generator().manual_seed(a.seed))[:4000].cuda()]
    d2 = torch.pdist(sample).square()
    bandwidth_sq = a.bandwidth ** 2 * d2[d2 > 0].median().item()
    prototypes = kmeans(z, min(a.prototypes, len(z)), a.seed)
    print(f"queries and prototypes in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    atlas, mean, done = None, None, 0
    for b in batches(ctxs, a.tokens_per_batch):
        _, p = sens.profiles([ctxs[i] for i in b])
        if atlas is None:
            atlas = torch.zeros(p.shape[1], len(prototypes), device="cuda")
            mean = torch.zeros(p.shape[1], device="cuda")
        atlas.addmm_(p.T, responses(z[b], prototypes, bandwidth_sq), alpha=1 / len(ctxs))
        mean += p.sum(0) / len(ctxs)
        done += len(b)
        if done // 1000 != (done - len(b)) // 1000:
            print(f"{done}/{len(ctxs)} contexts, {done / (time.time() - t0):.1f}/s", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    L, N = len(model.model.language_model.layers), model.config.text_config.intermediate_size
    torch.save({"atlas": atlas.half().cpu(), "prototypes": prototypes.cpu(), "bandwidth_sq": bandwidth_sq,
                "mean": mean.cpu(), "shape": (L, N), "model": a.model, "contexts": len(ctxs),
                "bandwidth": a.bandwidth}, a.out)
    print(f"{a.out}: atlas {tuple(atlas.shape)} from {len(ctxs)} contexts in {time.time() - t0:.0f}s", flush=True)

    if held:
        k = round(1e-3 * L * N)
        got = {"atlas": [], "mean profile": []}
        for b in batches(held, a.tokens_per_batch):
            zq, exact = sens.profiles([held[i] for i in b])
            est = responses(zq, prototypes, bandwidth_sq) @ atlas.T
            got["atlas"].append(topk_capture(est, exact, k))
            got["mean profile"].append(topk_capture(mean.expand_as(exact), exact, k))
        for name, v in got.items():
            print(f"top-{k} capture on {len(held)} held-out contexts, {name}: {torch.cat(v).mean().item():.3f}")


if __name__ == "__main__":
    main()
