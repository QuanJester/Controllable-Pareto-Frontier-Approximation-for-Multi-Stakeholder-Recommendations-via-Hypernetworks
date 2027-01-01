"""MMR greedy reranking baseline and Linear Core Interpolation ablation."""

from typing import Dict, List, Tuple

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
    """Exact sequential greedy MMR vectorized across a user batch (GPU or CPU).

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
def evaluate_mmr_sweep(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    loader,
    eval_ctx: EvalContext,
    cand_k: int = 100,
    lambdas: List[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0),
    user_batch_size: int = 250,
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
            selected_all, eval_ctx, e_base_items_norm, device=device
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
