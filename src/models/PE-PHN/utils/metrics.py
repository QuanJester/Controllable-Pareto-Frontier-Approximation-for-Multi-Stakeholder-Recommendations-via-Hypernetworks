"""Evaluation metrics (raw vs. legacy sigmoid), shuffle invariance test, and 2D Hypervolume."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class EvalContext:
    """Precomputed ground-truth structures for fast, exact Top-K evaluation."""

    test_users: List[int]
    test_dict: Dict[int, List[int]]
    gt_sets: List[set]
    gt_lens: np.ndarray
    idcg_arr: np.ndarray
    discounts: np.ndarray
    m_items: int
    k: int = 20

    @classmethod
    def build(cls, loader, k: int = 20) -> "EvalContext":
        test_dict = loader.testDict
        test_users = list(test_dict.keys())
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        cum_discounts = np.cumsum(discounts)
        gt_sets = [set(test_dict[u]) for u in test_users]
        gt_lens = np.array([len(test_dict[u]) for u in test_users], dtype=np.float64)
        ideal_lens = np.minimum(k, np.array([len(test_dict[u]) for u in test_users], dtype=np.int64))
        idcg_arr = np.where(ideal_lens > 0, cum_discounts[np.maximum(ideal_lens - 1, 0)], 1.0)
        return cls(
            test_users=test_users,
            test_dict=test_dict,
            gt_sets=gt_sets,
            gt_lens=gt_lens,
            idcg_arr=idcg_arr,
            discounts=discounts,
            m_items=loader.m_items,
            k=k,
        )


@torch.no_grad()
def precompute_nontrain_candidates(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    loader,
    cand_k: int = 100,
    user_batch_size: int = 500,
) -> torch.Tensor:
    """For every user [0..n_users-1], store top-cand_k non-train items by raw dot product."""
    device = u_emb.device
    n_users = loader.n_users
    cands = torch.empty((n_users, cand_k), dtype=torch.long, device=device)
    i_t = i_emb.T.contiguous()

    for start in range(0, n_users, user_batch_size):
        end = min(start + user_batch_size, n_users)
        bu = list(range(start, end))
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
        _, top_idx = torch.topk(scores, k=cand_k, dim=1)
        cands[start:end] = top_idx
    return cands


@torch.no_grad()
def get_topk_items(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    loader,
    test_users: List[int],
    k: int = 20,
    user_batch_size: int = 500,
    use_sigmoid: bool = False,
    item_perm: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Retrieve Top-K recommendations with either raw scores (clean) or legacy sigmoid (audit).

    - use_sigmoid=False: raw dot product + mask train items with -float('inf').
    - use_sigmoid=True : legacy sigmoid + mask with -(1 << 10) (reproduces advisor Sec 2.1 bug).
    """
    device = u_emb.device
    n_users = len(test_users)
    m_items = i_emb.shape[0]
    topk_out = np.empty((n_users, k), dtype=np.int64)

    tie_count = 0
    total_pairs = 0
    sig_one_count = 0
    total_entries = 0

    if item_perm is not None:
        item_perm = item_perm.to(device)
        inv_perm = torch.empty_like(item_perm)
        inv_perm[item_perm] = torch.arange(m_items, device=device)
        i_use = i_emb[item_perm]
    else:
        inv_perm = None
        i_use = i_emb

    i_use_t = i_use.T.contiguous()
    mask_val = -(1 << 10) if use_sigmoid else -float("inf")

    for start in range(0, n_users, user_batch_size):
        end = min(start + user_batch_size, n_users)
        bu = test_users[start:end]
        bu_t = torch.tensor(bu, dtype=torch.long, device=device)
        scores = torch.matmul(u_emb[bu_t], i_use_t)
        if use_sigmoid:
            scores = torch.sigmoid(scores)

        all_pos = loader.get_user_pos_items(bu)
        ex_r, ex_c = [], []
        for row_i, items in enumerate(all_pos):
            if len(items) > 0:
                ex_r.extend([row_i] * len(items))
                ex_c.extend(items)
        if ex_r:
            r_idx = torch.tensor(ex_r, dtype=torch.long, device=device)
            c_idx = torch.tensor(ex_c, dtype=torch.long, device=device)
            if inv_perm is not None:
                c_idx = inv_perm[c_idx]
            scores[r_idx, c_idx] = mask_val

        top_vals, top_idx = torch.topk(scores, k=k, dim=1)
        if item_perm is not None:
            top_idx = item_perm[top_idx]
        topk_out[start:end] = top_idx.cpu().numpy()

        if k > 1:
            diffs = (top_vals[:, :-1] - top_vals[:, 1:]).abs()
            tie_count += int((diffs == 0.0).sum().item())
            total_pairs += int(diffs.numel())
        if use_sigmoid:
            sig_one_count += int((top_vals == 1.0).sum().item())
        total_entries += int(top_vals.numel())

    diag = {
        "top20_exact_tie_pct": round(100.0 * float(tie_count) / float(max(total_pairs, 1)), 4),
        "top20_sigmoid_1_pct": round(100.0 * float(sig_one_count) / float(max(total_entries, 1)), 4),
    }
    return topk_out, diag


def build_head_tail_mask(loader, head_top_pct: float = 20.0) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build boolean is_head mask strictly from training interaction degrees (80/20 rule)."""
    deg = loader.items_D.astype(np.float64)
    thresh = float(np.percentile(deg, 100.0 - head_top_pct))
    is_head = deg >= thresh
    stats = {
        "head_top_pct": float(head_top_pct),
        "degree_threshold": thresh,
        "head_item_count": int(is_head.sum()),
        "tail_item_count": int((~is_head).sum()),
        "head_catalog_pct": round(100.0 * float(is_head.mean()), 2),
        "tail_catalog_pct": round(100.0 * float((~is_head).mean()), 2),
        "head_train_interaction_pct": round(100.0 * float(deg[is_head].sum() / deg.sum()), 2),
    }
    return is_head, stats


def compute_metrics_from_topk(
    topk_items: np.ndarray,
    eval_ctx: EvalContext,
    e_base_items_norm: torch.Tensor,
    device: torch.device,
    is_head_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute exact Recall@K, Precision@K, NDCG@K, F1@K, ILD@K (frozen E_base), Coverage@K.

    If `is_head_mask` is provided, also computes 80/20 producer fairness metrics:
      - tail_share     : fraction of Top-K slots allocated to the 80% Tail group
      - one_minus_gini : 1 - Gini coefficient of exposure counts across the entire item catalog
    """
    k = eval_ctx.k
    n_users = len(eval_ctx.test_users)
    gt_sets = eval_ctx.gt_sets
    discounts = eval_ctx.discounts

    recall_sum = 0.0
    hits_total = 0.0
    dcg_arr = np.empty(n_users, dtype=np.float64)
    gt_lens = eval_ctx.gt_lens

    for row_i in range(n_users):
        gt_s = gt_sets[row_i]
        row_preds = topk_items[row_i]
        h_cnt = 0
        dcg = 0.0
        for pos in range(k):
            if int(row_preds[pos]) in gt_s:
                h_cnt += 1
                dcg += discounts[pos]
        hits_total += h_cnt
        recall_sum += h_cnt / gt_lens[row_i]
        dcg_arr[row_i] = dcg

    recall = float(recall_sum / n_users)
    precision = float(hits_total / (n_users * k))
    ndcg = float(np.mean(dcg_arr / eval_ctx.idcg_arr))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    # Exact O(K*d) pairwise ILD on frozen normalized E_base item embeddings
    e_norm = e_base_items_norm.to(device)
    ild_sum = 0.0
    bs = 2048
    with torch.no_grad():
        for start in range(0, n_users, bs):
            idx = torch.as_tensor(topk_items[start : start + bs, :k], dtype=torch.long, device=device)
            vecs = e_norm[idx]
            sum_cos_offdiag = vecs.sum(dim=1).pow(2).sum(dim=1) - float(k)
            ild_batch = 1.0 - sum_cos_offdiag / float(k * (k - 1))
            ild_sum += float(ild_batch.sum().item())
    ild = ild_sum / float(n_users)
    coverage = float(np.unique(topk_items[:, :k]).size) / float(eval_ctx.m_items)

    res = {
        "recall": recall,
        "precision": precision,
        "ndcg": ndcg,
        "f1": f1,
        "ild": float(ild),
        "coverage": coverage,
    }
    if is_head_mask is not None:
        tail_share = float((~is_head_mask[topk_items[:, :k]]).mean())
        counts = np.bincount(topk_items[:, :k].ravel(), minlength=eval_ctx.m_items).astype(np.float64)
        total_c = counts.sum()
        if total_c > 0.0:
            s_counts = np.sort(counts)
            n = float(s_counts.size)
            idx_arr = np.arange(1, s_counts.size + 1, dtype=np.float64)
            gini = float((2.0 * np.sum(idx_arr * s_counts) / (n * total_c)) - (n + 1.0) / n)
        else:
            gini = 1.0
        res["tail_share"] = tail_share
        res["one_minus_gini"] = float(1.0 - gini)
    return res


def evaluate_embeddings(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    loader,
    eval_ctx: EvalContext,
    e_base_items_norm: torch.Tensor,
    user_batch_size: int = 500,
    use_sigmoid: bool = False,
    item_perm: Optional[torch.Tensor] = None,
    is_head_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Retrieve Top-K and compute full metric dict + tie/saturation diagnostics."""
    topk_items, diag = get_topk_items(
        u_emb,
        i_emb,
        loader,
        eval_ctx.test_users,
        k=eval_ctx.k,
        user_batch_size=user_batch_size,
        use_sigmoid=use_sigmoid,
        item_perm=item_perm,
    )
    metrics = compute_metrics_from_topk(
        topk_items, eval_ctx, e_base_items_norm, device=u_emb.device, is_head_mask=is_head_mask
    )
    metrics.update(diag)
    return metrics


def run_shuffle_invariance_test(
    u_emb: torch.Tensor,
    i_emb: torch.Tensor,
    loader,
    eval_ctx: EvalContext,
    e_base_items_norm: torch.Tensor,
    ref_metrics: Dict[str, float],
    seed: int = 12345,
    tol: float = 1e-6,
    is_head_mask: Optional[np.ndarray] = None,
) -> float:
    """Permute item columns randomly and assert Top-K ranking metrics stay invariant."""
    gen = torch.Generator(device=u_emb.device).manual_seed(seed)
    item_perm = torch.randperm(eval_ctx.m_items, generator=gen, device=u_emb.device)
    shuf_metrics = evaluate_embeddings(
        u_emb,
        i_emb,
        loader,
        eval_ctx,
        e_base_items_norm,
        use_sigmoid=False,
        item_perm=item_perm,
        is_head_mask=is_head_mask,
    )
    keys = ["recall", "precision", "ndcg", "f1", "ild", "coverage"]
    if is_head_mask is not None:
        keys.extend(["tail_share", "one_minus_gini"])
    max_diff = max(abs(ref_metrics[k] - shuf_metrics[k]) for k in keys)
    if max_diff >= tol:
        raise AssertionError(f"Shuffle invariance test FAILED: max_diff={max_diff:.3e} >= {tol:.3e}")
    return float(max_diff)


def compute_hypervolume_2d(
    points: List[Tuple[float, float]],
    ref: Tuple[float, float],
) -> Tuple[float, int]:
    """Exact 2D Hypervolume maximizing both objectives (Recall@20, ILD@20) above ref."""
    valid = [(r, d) for (r, d) in points if r > ref[0] and d > ref[1]]
    if not valid:
        return 0.0, 0
    valid.sort(key=lambda x: (-x[0], -x[1]))
    hv = 0.0
    prev_d = ref[1]
    n_nondom = 0
    for r, d in valid:
        if d > prev_d:
            hv += (r - ref[0]) * (d - prev_d)
            prev_d = d
            n_nondom += 1
    return float(hv), n_nondom


def compute_hypervolume_3d(
    points: List[Tuple[float, float, float]],
    ref: Tuple[float, float, float],
) -> Tuple[float, int]:
    """Exact 3D Hypervolume maximizing (x, y, z) above ref via exact 2D slice sweep along z."""
    valid = [(x, y, z) for (x, y, z) in points if x > ref[0] and y > ref[1] and z > ref[2]]
    if not valid:
        return 0.0, 0
    # Count non-dominated points in 3D
    n_nondom = 0
    for i, (xi, yi, zi) in enumerate(valid):
        dominated = False
        for j, (xj, yj, zj) in enumerate(valid):
            if i != j and xj >= xi and yj >= yi and zj >= zi and (xj > xi or yj > yi or zj > zi):
                dominated = True
                break
        if not dominated:
            n_nondom += 1

    # Exact slice integration over unique z breakpoints
    z_levels = sorted({ref[2]} | {p[2] for p in valid})
    hv = 0.0
    for idx in range(len(z_levels) - 1):
        z_lo = z_levels[idx]
        z_hi = z_levels[idx + 1]
        dz = z_hi - z_lo
        if dz <= 0.0:
            continue
        active_2d = [(x, y) for (x, y, z) in valid if z >= z_hi]
        area_2d, _ = compute_hypervolume_2d(active_2d, (ref[0], ref[1]))
        hv += area_2d * dz
    return float(hv), n_nondom
