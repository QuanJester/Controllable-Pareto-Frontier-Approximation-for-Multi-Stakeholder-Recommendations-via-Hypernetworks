"""Loss functions and initial Gradient-Norm calibration for PE-PHN."""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def bpr_loss_fn(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    batch_users: torch.Tensor,
    pos_items: torch.Tensor,
    neg_items: torch.Tensor,
) -> torch.Tensor:
    """Pure pairwise softplus BPR loss on raw dot-product scores (NO sigmoid)."""
    pos_scores = (u_emb[batch_users] * i_emb[pos_items]).sum(dim=1)
    neg_scores = (u_emb[batch_users] * i_emb[neg_items]).sum(dim=1)
    return F.softplus(neg_scores - pos_scores).mean()


def zscore_diversity_loss(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    batch_users: torch.Tensor,
    cand_pool: torch.Tensor,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Z-score normalized softmax cosine-diversity loss on strictly non-train candidates.

    Prevents the logit-scaling shortcut where inflating raw dot products pushes softmax
    onto 1 item (sum y_hat^2 -> 1) without changing the top-K ranking.
    Uses the exact O(C * d) identity on frozen normalized E_base item embeddings.

    Returns:
        (div_loss, mean_sum_y_sq)
    """
    pool_size = cand_pool.shape[1]
    if c_sub < pool_size:
        col_idx = torch.randperm(pool_size, device=batch_users.device)[:c_sub]
        cands = cand_pool[batch_users][:, col_idx]
    else:
        cands = cand_pool[batch_users]

    raw_scores = (u_emb[batch_users].unsqueeze(1) * i_emb[cands]).sum(dim=-1)  # [B, C]
    mu = raw_scores.mean(dim=1, keepdim=True)
    std = raw_scores.std(dim=1, keepdim=True, unbiased=False) + 1e-6
    probs = F.softmax(((raw_scores - mu) / std) / tau, dim=1)  # [B, C]

    e_cand = e_base_items_norm[cands]  # [B, C, d]
    sum_y_sq = probs.pow(2).sum(dim=1)  # [B]
    weighted_emb = (probs.unsqueeze(-1) * e_cand).sum(dim=1)  # [B, d]
    div_loss = (weighted_emb.pow(2).sum(dim=1) - sum_y_sq).mean()
    return div_loss, sum_y_sq.mean()


def measure_initial_grad_norms(
    model: nn.Module,
    triples: np.ndarray,
    cand_pool: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
    n_batches: int = 5,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Dict[str, float]:
    """Measure average L2 gradient norms of BPR and Z-score Diversity at t = 0."""
    model.train()
    ray = torch.tensor([0.5, 0.5], device=device)
    bpr_norms, div_norms = [], []
    bpr_vals, div_vals = [], []

    def _total_grad_norm() -> float:
        sq = 0.0
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum().item())
        return float(np.sqrt(sq))

    perm = np.random.permutation(len(triples))
    n_use = min(n_batches, len(triples) // batch_size)
    for b in range(n_use):
        idx = perm[b * batch_size : (b + 1) * batch_size]
        bu = torch.tensor(triples[idx, 0], dtype=torch.long, device=device)
        bp = torch.tensor(triples[idx, 1], dtype=torch.long, device=device)
        bn = torch.tensor(triples[idx, 2], dtype=torch.long, device=device)

        model.zero_grad()
        u_emb, i_emb = model.predict(ray)
        l_bpr = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
        l_bpr.backward()
        bpr_norms.append(_total_grad_norm())
        bpr_vals.append(float(l_bpr.detach().item()))

        model.zero_grad()
        u_emb, i_emb = model.predict(ray)
        l_div, _ = zscore_diversity_loss(
            u_emb, i_emb, e_base_items_norm, bu, cand_pool, c_sub=c_sub, tau=tau
        )
        l_div.backward()
        div_norms.append(_total_grad_norm())
        div_vals.append(float(l_div.detach().item()))

    model.zero_grad()
    g_bpr = float(np.mean(bpr_norms))
    g_div = float(np.mean(div_norms))
    if not np.isfinite(g_bpr) or g_bpr <= 0.0:
        raise RuntimeError(f"Invalid initial BPR gradient norm: {g_bpr}")
    if not np.isfinite(g_div) or g_div <= 0.0:
        raise RuntimeError(f"Invalid initial Diversity gradient norm: {g_div}")

    return {
        "g_bpr_0": g_bpr,
        "g_div_0": g_div,
        "beta_bpr_over_div": g_bpr / g_div,
        "init_bpr_val": float(np.mean(bpr_vals)),
        "init_div_val": float(np.mean(div_vals)),
        "value_ratio_div_over_bpr": float(np.mean(div_vals)) / max(float(np.mean(bpr_vals)), 1e-12),
        "n_batches": n_use,
    }
