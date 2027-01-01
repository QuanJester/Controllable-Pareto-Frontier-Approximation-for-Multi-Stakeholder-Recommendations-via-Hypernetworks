"""MMR greedy reranking baseline and Linear Core Interpolation ablation."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .metrics import EvalContext, compute_metrics_from_topk


@torch.no_grad()
def mmr_greedy_batch(
    cands: torch.Tensor,
    rel: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    lam: float = 0.5,
    top_k: int = 20,
) -> torch.Tensor:
    r"""Exact sequential greedy MMR vectorized across a user batch (GPU or CPU).

    Formula at each step k:
        i* = argmax_{i in C \ S} [ lam * rel(u, i) - (1 - lam) * max_{j in S} cos(e_i, e_j) ]
    """
    bs, cand_k = cands.shape
    device = cands.device
    vecs = e_base_items_norm[cands]  # [B, C, d]
    sim = torch.bmm(vecs, vecs.transpose(1, 2))  # [B, C, C]

    selected_mask = torch.zeros(bs, cand_k, dtype=torch.bool, device=device)
    batch_ar = torch.arange(bs, device=device)

    # First item is always highest relevance
    picked_pos = rel.argmax(dim=1)
    selected_mask[batch_ar, picked_pos] = True
    picked_items = torch.empty((bs, top_k), dtype=torch.long, device=device)
    picked_items[:, 0] = cands[batch_ar, picked_pos]
    max_sim = sim[batch_ar, :, picked_pos]

    for step in range(1, top_k):
        mmr_score = (lam * rel - (1.0 - lam) * max_sim).masked_fill(selected_mask, -float("inf"))
        picked_pos = mmr_score.argmax(dim=1)
        selected_mask[batch_ar, picked_pos] = True
        picked_items[:, step] = cands[batch_ar, picked_pos]
        max_sim = torch.maximum(max_sim, sim[batch_ar, :, picked_pos])

    return picked_items


@torch.no_grad()
def fair_mmr_greedy_batch(
    cands: torch.Tensor,
    rel: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    is_tail_mask_t: torch.Tensor,
    ray: Tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    top_k: int = 20,
) -> torch.Tensor:
    r"""Exact 3-term sequential greedy Fair-MMR vectorized across a user batch.

    Formula at each step k >= 1 (with p1 + p2 + p3 = 1, rel in [0, 1], tail in {0, 1}):
        i* = argmax_{i in C \ S} [ p1 * rel(u, i) - p2 * max_{j in S} cos(e_i, e_j) + p3 * I[i in Tail_80%] ]

    Step k = 0 selects argmax_{i in C} [ p1 * rel(u, i) + p3 * I[i in Tail_80%] ].
    Exact reduction: ray=(lam, 1-lam, 0) matches 2-term MMR(lam) identically.
    """
    p1, p2, p3 = float(ray[0]), float(ray[1]), float(ray[2])
    bs, cand_k = cands.shape
    device = cands.device
    tail_bonus = is_tail_mask_t[cands]  # [B, C], float32 in {0.0, 1.0}
    vecs = e_base_items_norm[cands]  # [B, C, d]
    sim = torch.bmm(vecs, vecs.transpose(1, 2))  # [B, C, C]

    selected_mask = torch.zeros(bs, cand_k, dtype=torch.bool, device=device)
    batch_ar = torch.arange(bs, device=device)

    # First item maximizes relevance + fairness bonus (no selected items yet)
    init_score = p1 * rel + p3 * tail_bonus
    picked_pos = init_score.argmax(dim=1)
    selected_mask[batch_ar, picked_pos] = True
    picked_items = torch.empty((bs, top_k), dtype=torch.long, device=device)
    picked_items[:, 0] = cands[batch_ar, picked_pos]
    max_sim = sim[batch_ar, :, picked_pos]

    for step in range(1, top_k):
        score = (p1 * rel - p2 * max_sim + p3 * tail_bonus).masked_fill(selected_mask, -float("inf"))
        picked_pos = score.argmax(dim=1)
        selected_mask[batch_ar, picked_pos] = True
        picked_items[:, step] = cands[batch_ar, picked_pos]
        max_sim = torch.maximum(max_sim, sim[batch_ar, :, picked_pos])

    return picked_items


@torch.no_grad()
def evaluate_fair_mmr_simplex(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    loader,
    eval_ctx: EvalContext,
    is_head_mask: np.ndarray,
    cand_k: int = 100,
    rays: List[Tuple[float, float, float]] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    user_batch_size: int = 250,
) -> List[Dict]:
    """Retrieve top-cand_k non-train items once, then sweep 3-term Fair-MMR over a simplex ray grid."""
    device = u_emb.device
    test_users = eval_ctx.test_users
    n_users = len(test_users)
    top_k = eval_ctx.k
    i_t = i_emb.T.contiguous()
    is_tail_mask_t = torch.tensor((~is_head_mask).astype(np.float32), device=device)

    all_cands, all_rels = [], []
    for start in range(0, n_users, user_batch_size):
        end = min(start + user_batch_size, n_users)
        bu = test_users[start:end]
        bu_t = torch.tensor(bu, dtype=torch.long, device=device)
        scores = torch.matmul(u_emb[bu_t], i_t)

        all_pos = loader.get_user_pos_items(bu)
        ex_r, ex_c = [], []
        for row_i, items in enumerate(all_pos):
            if len(items) > 0:
                ex_r.extend([row_i] * len(items))
                ex_c.extend(items)
        if ex_r:
            scores[
                torch.tensor(ex_r, dtype=torch.long, device=device),
                torch.tensor(ex_c, dtype=torch.long, device=device),
            ] = -float("inf")

        top_scores, top_idx = torch.topk(scores, k=cand_k, dim=1)
        s_min = top_scores.min(dim=1, keepdim=True).values
        s_max = top_scores.max(dim=1, keepdim=True).values
        rel = (top_scores - s_min) / (s_max - s_min + 1e-8)
        all_cands.append(top_idx)
        all_rels.append(rel)

    results = []
    for ray in rays:
        selected_all = np.empty((n_users, top_k), dtype=np.int64)
        offset = 0
        for cands, rel in zip(all_cands, all_rels):
            bs = cands.shape[0]
            picked = fair_mmr_greedy_batch(
                cands, rel, e_base_items_norm, is_tail_mask_t, ray=ray, top_k=top_k
            )
            selected_all[offset : offset + bs] = picked.cpu().numpy()
            offset += bs
        row = compute_metrics_from_topk(
            selected_all, eval_ctx, e_base_items_norm, device=device, is_head_mask=is_head_mask
        )
        row["ray"] = [float(ray[0]), float(ray[1]), float(ray[2])]
        results.append(row)
    return results


@torch.no_grad()
def evaluate_mmr_sweep(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    loader,
    eval_ctx: EvalContext,
    cand_k: int = 100,
    lambdas: List[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0),
    user_batch_size: int = 250,
    is_head_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Retrieve top-cand_k non-train items once, then sweep greedy MMR over lambdas."""
    device = u_emb.device
    test_users = eval_ctx.test_users
    n_users = len(test_users)
    top_k = eval_ctx.k
    i_t = i_emb.T.contiguous()

    all_cands, all_rels = [], []
    for start in range(0, n_users, user_batch_size):
        end = min(start + user_batch_size, n_users)
        bu = test_users[start:end]
        bu_t = torch.tensor(bu, dtype=torch.long, device=device)
        scores = torch.matmul(u_emb[bu_t], i_t)

        all_pos = loader.get_user_pos_items(bu)
        ex_r, ex_c = [], []
        for row_i, items in enumerate(all_pos):
            if len(items) > 0:
                ex_r.extend([row_i] * len(items))
                ex_c.extend(items)
        if ex_r:
            scores[
                torch.tensor(ex_r, dtype=torch.long, device=device),
                torch.tensor(ex_c, dtype=torch.long, device=device),
            ] = -float("inf")

        top_scores, top_idx = torch.topk(scores, k=cand_k, dim=1)
        s_min = top_scores.min(dim=1, keepdim=True).values
        s_max = top_scores.max(dim=1, keepdim=True).values
        rel = (top_scores - s_min) / (s_max - s_min + 1e-8)
        all_cands.append(top_idx)
        all_rels.append(rel)

    results = {}
    for lam in lambdas:
        selected_all = np.empty((n_users, top_k), dtype=np.int64)
        offset = 0
        for cands, rel in zip(all_cands, all_rels):
            bs = cands.shape[0]
            picked = mmr_greedy_batch(cands, rel, e_base_items_norm, lam=float(lam), top_k=top_k)
            selected_all[offset : offset + bs] = picked.cpu().numpy()
            offset += bs
        results[str(float(lam))] = compute_metrics_from_topk(
            selected_all, eval_ctx, e_base_items_norm, device=device, is_head_mask=is_head_mask
        )
    return results


@torch.no_grad()
def predict_linear_core_interp(model, p_div: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linear core interpolation ablation: (1 - p_div) * R(0) + p_div * R(1)."""
    dev = model.E_base.device
    m0 = model.MLP(torch.tensor([1.0, 0.0], device=dev))
    m1 = model.MLP(torch.tensor([0.0, 1.0], device=dev))
    w_u0 = model.weight_generator[0](m0).view(model.rank, model.rank)
    w_i0 = model.weight_generator[1](m0).view(model.rank, model.rank)
    w_u1 = model.weight_generator[0](m1).view(model.rank, model.rank)
    w_i1 = model.weight_generator[1](m1).view(model.rank, model.rank)

    w_u = (1.0 - p_div) * w_u0 + p_div * w_u1
    w_i = (1.0 - p_div) * w_i0 + p_div * w_i1

    du = torch.matmul(model.A_u_prop, torch.matmul(w_u, model.user_lora_b))
    di = torch.matmul(model.A_i_prop, torch.matmul(w_i, model.item_lora_b))
    all_emb = model.E_base + model.scaling * (du + di)
    return torch.split(all_emb, [model.n_users, model.m_items], dim=0)


@torch.no_grad()
def predict_3corner_core_interp(model, ray_3: Tuple[float, float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
    """3-corner simplex linear interpolation: sum_t p_t * R(e_t) for 3-task ablation."""
    dev = model.E_base.device
    p0, p1, p2 = float(ray_3[0]), float(ray_3[1]), float(ray_3[2])
    corners = [
        torch.tensor([1.0, 0.0, 0.0], device=dev),
        torch.tensor([0.0, 1.0, 0.0], device=dev),
        torch.tensor([0.0, 0.0, 1.0], device=dev),
    ]
    w_u = torch.zeros(model.rank, model.rank, device=dev, dtype=model.E_base.dtype)
    w_i = torch.zeros(model.rank, model.rank, device=dev, dtype=model.E_base.dtype)
    for weight, c_ray in zip((p0, p1, p2), corners):
        mc = model.MLP(c_ray)
        w_u = w_u + weight * model.weight_generator[0](mc).view(model.rank, model.rank)
        w_i = w_i + weight * model.weight_generator[1](mc).view(model.rank, model.rank)

    du = torch.matmul(model.A_u_prop, torch.matmul(w_u, model.user_lora_b))
    di = torch.matmul(model.A_i_prop, torch.matmul(w_i, model.item_lora_b))
    all_emb = model.E_base + model.scaling * (du + di)
    return torch.split(all_emb, [model.n_users, model.m_items], dim=0)
