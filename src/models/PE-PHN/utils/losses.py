"""Loss functions and initial Gradient-Norm calibration for PE-PHN."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linprog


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


def zscore_div_and_fairness_losses(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    is_head_mask_t: torch.Tensor,
    batch_users: torch.Tensor,
    cand_pool: torch.Tensor,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Z-score Cosine Diversity AND 80/20 Producer Fairness losses on shared softmax.

    - div_loss : exact O(C*d) expected pairwise cosine similarity on frozen E_base_items_norm
    - fair_loss: E_u[sum_i y_hat_{ui} * I(i in Head_20%)] — minimizing promotes 80% Tail producers!
    - mean_sum_y_sq: diagnostic check ensuring softmax does not collapse to 1 item.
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

    e_cand = e_base_items_norm[cands]
    sum_y_sq = probs.pow(2).sum(dim=1)
    weighted_emb = (probs.unsqueeze(-1) * e_cand).sum(dim=1)
    div_loss = (weighted_emb.pow(2).sum(dim=1) - sum_y_sq).mean()

    head_flags = is_head_mask_t[cands]  # [B, C], float32 {0.0, 1.0}
    fair_loss = (probs * head_flags).sum(dim=1).mean()
    return div_loss, fair_loss, sum_y_sq.mean()


def measure_initial_grad_norms_3task(
    model: nn.Module,
    triples: np.ndarray,
    cand_pool: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    is_head_mask_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
    n_batches: int = 5,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Dict[str, float]:
    """Measure average L2 gradient norms for (BPR, Diversity, Fairness) at t = 0."""
    model.train()
    ray = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], device=device)
    norms = {"bpr": [], "div": [], "fair": []}
    vals = {"bpr": [], "div": [], "fair": []}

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
        norms["bpr"].append(_total_grad_norm())
        vals["bpr"].append(float(l_bpr.detach().item()))

        model.zero_grad()
        u_emb, i_emb = model.predict(ray)
        l_div, _, _ = zscore_div_and_fairness_losses(
            u_emb, i_emb, e_base_items_norm, is_head_mask_t, bu, cand_pool, c_sub=c_sub, tau=tau
        )
        l_div.backward()
        norms["div"].append(_total_grad_norm())
        vals["div"].append(float(l_div.detach().item()))

        model.zero_grad()
        u_emb, i_emb = model.predict(ray)
        _, l_fair, _ = zscore_div_and_fairness_losses(
            u_emb, i_emb, e_base_items_norm, is_head_mask_t, bu, cand_pool, c_sub=c_sub, tau=tau
        )
        l_fair.backward()
        norms["fair"].append(_total_grad_norm())
        vals["fair"].append(float(l_fair.detach().item()))

    model.zero_grad()
    out = {}
    for k in ("bpr", "div", "fair"):
        g = float(np.mean(norms[k]))
        if not np.isfinite(g) or g <= 0.0:
            raise RuntimeError(f"Invalid initial {k} gradient norm: {g}")
        out[f"g_{k}_0"] = g
        out[f"init_{k}_val"] = float(np.mean(vals[k]))
    out["n_batches"] = n_use
    return out


def solve_epo_alpha(
    losses_np: np.ndarray,
    G_gram: np.ndarray,
    ray_np: np.ndarray,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, str]:
    """Exact Pareto Optimal (EPO) LP solver (Mahapatra & Rajan, ICML 2020) via HiGHS.

    Matches `ExactParetoLP` in `src/models/hypernets/ParetoHypernet/phn/solvers.py`:
      - When non-uniformity mu_rl > eps -> balancing LP ("bal")
      - When mu_rl <= eps               -> dominance LP ("dom")
      - On numerical failure            -> relaxed descent LP ("rel"), else ray fallback ("fallback")

    Returns:
        (alpha_scaled, mode) where alpha_scaled >= 0 and sum(alpha_scaled) == m.
    """
    m = len(losses_np)
    l = np.maximum(np.asarray(losses_np, dtype=np.float64), 1e-8)
    r = np.maximum(np.asarray(ray_np, dtype=np.float64), 1e-6)
    r = r / r.sum()
    C = np.asarray(G_gram, dtype=np.float64)

    rl = r * l
    l_hat = rl / rl.sum()
    log_term = np.log(np.maximum(l_hat * m, 1e-12))
    mu_rl = float(np.sum(l_hat * log_term))
    a = r * (log_term - mu_rl)
    Ca = C @ a

    A_eq = np.ones((1, m), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * m

    def _solve_relaxed() -> Tuple[np.ndarray, str]:
        res_rel = linprog(
            c=-C.sum(axis=1),
            A_ub=-C,
            b_ub=np.zeros(m, dtype=np.float64),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if res_rel.success and res_rel.x is not None and np.all(np.isfinite(res_rel.x)):
            x = np.maximum(res_rel.x, 0.0)
            s = x.sum()
            if s > 0:
                return (x / s) * m, "rel"
        return r * m, "fallback"

    if mu_rl > eps:
        J = Ca > 0
        if np.any(J):
            rhs = Ca.copy()
            rhs[J] = -np.inf
            rhs[np.where(rl == np.max(rl))[0]] = 0.0
        else:
            rhs = np.zeros(m, dtype=np.float64)
        mask = np.isfinite(rhs)
        A_ub = -C[mask] if np.any(mask) else None
        b_ub = -rhs[mask] if np.any(mask) else None

        res = linprog(
            c=-Ca,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if res.success and res.x is not None and np.all(np.isfinite(res.x)):
            x = np.maximum(res.x, 0.0)
            s = x.sum()
            if s > 0:
                return (x / s) * m, "bal"
        return _solve_relaxed()

    c_dom = -C.sum(axis=1)
    A_ub = np.vstack([-C, -Ca[None, :]])
    b_ub = np.concatenate([np.zeros(m, dtype=np.float64), [max(-float(np.max(Ca)), 0.0)]])
    res = linprog(
        c=c_dom,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if res.success and res.x is not None and np.all(np.isfinite(res.x)):
        x = np.maximum(res.x, 0.0)
        s = x.sum()
        if s > 0:
            return (x / s) * m, "dom"
    return _solve_relaxed()


def epo_backward_step(
    model: nn.Module,
    losses_list: List[torch.Tensor],
    ray: torch.Tensor,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, str]:
    """Compute per-task gradients, solve EPO LP, and populate `p.grad` directly (no extra backward)."""
    m = len(losses_list)
    params = [p for p in model.parameters() if p.requires_grad]
    per_task_grads = [
        torch.autograd.grad(losses_list[k], params, retain_graph=(k < m - 1))
        for k in range(m)
    ]

    flat_grads = [torch.cat([g.detach().reshape(-1) for g in grads]) for grads in per_task_grads]
    G = torch.stack(flat_grads).double()
    G_gram = (G @ G.T).cpu().numpy()
    losses_np = np.array([float(loss.detach().item()) for loss in losses_list], dtype=np.float64)
    ray_np = ray.detach().cpu().numpy().astype(np.float64)

    alpha_scaled, mode = solve_epo_alpha(losses_np, G_gram, ray_np, eps=eps)

    for p_idx, p in enumerate(params):
        comb = torch.zeros_like(p, dtype=per_task_grads[0][p_idx].dtype)
        for k in range(m):
            w = float(alpha_scaled[k])
            if w != 0.0:
                comb = comb + w * per_task_grads[k][p_idx]
        p.grad = comb

    return alpha_scaled, mode

