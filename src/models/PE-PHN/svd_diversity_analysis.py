"""Cosine diversity loss and SVD intrinsic-rank analysis for LightGCN delta weights."""

import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

PE_PHN_DIR = os.path.dirname(os.path.abspath(__file__))
if PE_PHN_DIR not in sys.path:
    sys.path.insert(0, PE_PHN_DIR)

from train_lightgcn import (
    DEFAULT_DATA_ROOT,
    DEFAULT_EMBEDDING_DIR,
    DEFAULT_PLOT_DIR,
    EmbeddingWeightStore,
    LightGCN,
    LightGCNDataLoader,
    LightGCNTrainer,
)

DEFAULT_REPORT_DIR = os.path.join(PE_PHN_DIR, "reports")


def cosine_diversity_loss(
    user_emb,
    item_emb_candidates,
    temperature=1.0,
    score_mode="softmax",
    eps=1e-8,
):
    """Compute score-weighted pairwise cosine similarity loss among recommended items.

    Implements:
        L_div(u) = sum_{i in I_u} sum_{j in I_u, j != i} y_hat_{ui} * y_hat_{uj}
                   * (e_i^T e_j) / (||e_i|| * ||e_j||)
    using the exact O(|I_u| * d) identity:
        ||sum_i y_hat_{ui} * norm(e_i)||_2^2 - sum_i y_hat_{ui}^2 * ||norm(e_i)||_2^2.
    """
    if item_emb_candidates.dim() == 3:
        # (B, C, d) per-user candidates
        scores = torch.einsum("bd,bcd->bc", user_emb, item_emb_candidates)
        e_norm = F.normalize(item_emb_candidates, p=2, dim=-1, eps=eps)
        e_sq_norm = torch.sum(e_norm * e_norm, dim=-1)
    elif item_emb_candidates.dim() == 2:
        # (C, d) shared candidate pool
        scores = torch.matmul(user_emb, item_emb_candidates.t())
        e_norm = F.normalize(item_emb_candidates, p=2, dim=-1, eps=eps)
        e_sq_norm = torch.sum(e_norm * e_norm, dim=-1).unsqueeze(0)
    else:
        raise ValueError(
            f"item_emb_candidates must be 2D (C, d) or 3D (B, C, d), got shape {tuple(item_emb_candidates.shape)}."
        )

    if score_mode == "softmax":
        y_hat = torch.softmax(scores / temperature, dim=-1)
    elif score_mode == "sigmoid":
        y_hat = torch.sigmoid(scores / temperature)
    else:
        raise ValueError(f"Unsupported score_mode={score_mode!r}; expected 'softmax' or 'sigmoid'.")

    if item_emb_candidates.dim() == 3:
        weighted_sum = torch.einsum("bc,bcd->bd", y_hat, e_norm)
    else:
        weighted_sum = torch.matmul(y_hat, e_norm)

    total_sq = torch.sum(weighted_sum * weighted_sum, dim=-1)
    diag_sq = torch.sum((y_hat * y_hat) * e_sq_norm, dim=-1)
    loss_per_user = total_sq - diag_sq

    if score_mode == "sigmoid":
        c_len = item_emb_candidates.size(-2)
        loss_per_user = loss_per_user / float(max(c_len * (c_len - 1), 1))

    return loss_per_user.mean()


def compute_svd_stats(matrix):
    """Compute singular value spectrum, cumulative explained energy, and rank metrics."""
    mat = matrix.detach().cpu().to(torch.float64)
    s = torch.linalg.svdvals(mat).numpy()
    energy = s ** 2
    total_energy = float(energy.sum())

    if total_energy > 0.0:
        cum_energy = np.cumsum(energy) / total_energy
    else:
        cum_energy = np.zeros_like(energy)

    norm_sv = (s / s[0]) if s[0] > 0.0 else np.zeros_like(s)

    def _rank_at(threshold):
        if total_energy <= 0.0:
            return len(s)
        idx = int(np.searchsorted(cum_energy, threshold, side="left"))
        return min(idx + 1, len(s))

    s_sum = float(s.sum())
    if s_sum > 0.0:
        p = s / s_sum
        p_pos = p[p > 1e-15]
        effective_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos)))) if len(p_pos) > 0 else 0.0
    else:
        effective_rank = 0.0

    stable_rank = float(total_energy / (s[0] ** 2)) if s[0] > 0.0 else 0.0

    return {
        "dim": int(len(s)),
        "singular_values": s.tolist(),
        "normalized_sv": norm_sv.tolist(),
        "cum_energy": cum_energy.tolist(),
        "r_80": _rank_at(0.80),
        "r_90": _rank_at(0.90),
        "r_95": _rank_at(0.95),
        "r_99": _rank_at(0.99),
        "effective_rank": effective_rank,
        "stable_rank": stable_rank,
        "frobenius_norm": float(np.sqrt(total_energy)),
    }


def evaluate_accuracy_and_diversity(
    model,
    loader,
    ref_item_emb,
    topks,
    test_u_batch_size=256,
    candidate_size=50,
    temperature=1.0,
    score_mode="softmax",
):
    """Evaluate Recall@K, Precision@K, NDCG@K, F1@K, fixed-reference ILD@K, and DivLoss."""
    model.eval()
    device = model.embedding_user.weight.device
    test_dict = loader.testDict
    users = list(test_dict.keys())
    n_users = len(users)
    max_k = max(topks)
    eval_top_k = max(max_k, candidate_size)

    ref_item_norm = F.normalize(ref_item_emb.to(device), p=2, dim=-1, eps=1e-8)

    sums = {
        "precision": np.zeros(len(topks), dtype=np.float64),
        "recall": np.zeros(len(topks), dtype=np.float64),
        "ndcg": np.zeros(len(topks), dtype=np.float64),
        "ild": np.zeros(len(topks), dtype=np.float64),
    }
    div_loss_sum = 0.0

    with torch.no_grad():
        all_users, all_items = model.computer()
        cand_k = min(candidate_size, all_items.size(0))
        eval_top_k = min(eval_top_k, all_items.size(0))

        for start in range(0, n_users, test_u_batch_size):
            batch_users = users[start : start + test_u_batch_size]
            all_pos = loader.get_user_pos_items(batch_users)
            ground_true = [test_dict[u] for u in batch_users]
            batch_users_gpu = torch.tensor(batch_users, dtype=torch.long, device=device)

            rating = model.f(torch.matmul(all_users[batch_users_gpu], all_items.t()))
            exclude_index, exclude_items = [], []
            for row_i, items in enumerate(all_pos):
                if len(items) > 0:
                    exclude_index.extend([row_i] * len(items))
                    exclude_items.extend(items)
            if exclude_index:
                rating[exclude_index, exclude_items] = -(1 << 10)

            _, top_indices = torch.topk(rating, k=eval_top_k)
            rating_k = top_indices[:, :max_k]
            batch_metrics = LightGCNTrainer._compute_metrics_batch(
                ground_true, rating_k.cpu().numpy(), topks
            )
            for key in ("precision", "recall", "ndcg"):
                sums[key] += batch_metrics[key]

            for k_idx, k in enumerate(topks):
                if k <= 1:
                    continue
                e_topk = ref_item_norm[top_indices[:, :k]]
                sum_e = e_topk.sum(dim=1)
                pair_sum = torch.sum(sum_e * sum_e, dim=-1) - float(k)
                ild_batch = 1.0 - pair_sum / float(k * (k - 1))
                sums["ild"][k_idx] += float(ild_batch.sum().item())

            cand_emb = all_items[top_indices[:, :cand_k]]
            batch_div = cosine_diversity_loss(
                all_users[batch_users_gpu],
                cand_emb,
                temperature=temperature,
                score_mode=score_mode,
            )
            div_loss_sum += float(batch_div.item()) * len(batch_users)

    results = {
        "precision": (sums["precision"] / float(n_users)).tolist(),
        "recall": (sums["recall"] / float(n_users)).tolist(),
        "ndcg": (sums["ndcg"] / float(n_users)).tolist(),
        "ild": (sums["ild"] / float(n_users)).tolist(),
    }
    results["f1"] = [
        LightGCNTrainer._compute_f1(p, r) for p, r in zip(results["precision"], results["recall"])
    ]
    results["div_loss"] = float(div_loss_sum / float(n_users))
    return results


def finetune_with_diversity(
    model,
    loader,
    ft_epochs,
    lr=1e-3,
    decay=1e-4,
    bpr_batch_size=4096,
    bpr_weight=1.0,
    lambda_div=1.0,
    div_users_per_batch=128,
    candidate_size=50,
    temperature=1.0,
    score_mode="softmax",
):
    """Fine-tune all layer-0 LightGCN embeddings with BPR + Cosine Diversity Loss."""
    if not model.dropout and not model.A_split and model.Graph.layout != torch.sparse_csr:
        model.Graph = model.Graph.to_sparse_csr()

    device = model.embedding_user.weight.device
    optimizer = optim.Adam(model.parameters(), lr=lr)
    ft_logs = {"epoch": [], "bpr_loss": [], "div_loss": [], "total_loss": []}

    for epoch in range(1, ft_epochs + 1):
        model.train()
        t_start = time.perf_counter()
        triples = loader.sample_bpr_triples()
        users = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
        pos_items = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
        neg_items = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

        shuffle_idx = np.arange(len(users))
        np.random.shuffle(shuffle_idx)
        users = users[shuffle_idx]
        pos_items = pos_items[shuffle_idx]
        neg_items = neg_items[shuffle_idx]

        n_batches = max(1, (len(users) + bpr_batch_size - 1) // bpr_batch_size)
        sum_bpr = 0.0
        sum_div = 0.0
        sum_tot = 0.0

        for start in range(0, len(users), bpr_batch_size):
            end = start + bpr_batch_size
            batch_u = users[start:end]
            batch_pos = pos_items[start:end]
            batch_neg = neg_items[start:end]

            all_users, all_items = model.computer()
            u_emb = all_users[batch_u]
            pos_emb = all_items[batch_pos]
            neg_emb = all_items[batch_neg]

            u_ego = model.embedding_user(batch_u)
            pos_ego = model.embedding_item(batch_pos)
            neg_ego = model.embedding_item(batch_neg)
            reg_loss = (
                0.5
                * (u_ego.norm(2).pow(2) + pos_ego.norm(2).pow(2) + neg_ego.norm(2).pow(2))
                / float(len(batch_u))
            )

            pos_scores = torch.sum(u_emb * pos_emb, dim=1)
            neg_scores = torch.sum(u_emb * neg_emb, dim=1)
            l_bpr = torch.mean(F.softplus(neg_scores - pos_scores))

            if lambda_div > 0.0:
                unique_u = torch.unique(batch_u)
                if len(unique_u) > div_users_per_batch:
                    perm = torch.randperm(len(unique_u), device=device)[:div_users_per_batch]
                    div_u = unique_u[perm]
                else:
                    div_u = unique_u

                with torch.no_grad():
                    div_scores = torch.matmul(all_users[div_u], all_items.t())
                    cand_k = min(candidate_size, all_items.size(0))
                    _, top_idx = torch.topk(div_scores, k=cand_k, dim=1)

                cand_emb = all_items[top_idx]
                l_div = cosine_diversity_loss(
                    all_users[div_u],
                    cand_emb,
                    temperature=temperature,
                    score_mode=score_mode,
                )
            else:
                l_div = torch.zeros((), device=device, dtype=l_bpr.dtype)

            total_loss = bpr_weight * l_bpr + lambda_div * l_div + decay * reg_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            sum_bpr += float(l_bpr.detach().cpu().item())
            sum_div += float(l_div.detach().cpu().item())
            sum_tot += float(total_loss.detach().cpu().item())

        avg_bpr = sum_bpr / n_batches
        avg_div = sum_div / n_batches
        avg_tot = sum_tot / n_batches
        dt = time.perf_counter() - t_start

        ft_logs["epoch"].append(epoch)
        ft_logs["bpr_loss"].append(avg_bpr)
        ft_logs["div_loss"].append(avg_div)
        ft_logs["total_loss"].append(avg_tot)
        print(
            f"[Fine-tune {epoch}/{ft_epochs}] total={avg_tot:.4f} | "
            f"bpr={avg_bpr:.4f} | div={avg_div:.4f} | time={dt:.2f}s"
        )

    return ft_logs


def _plot_svd_reports(report, plot_dir, show=False):
    """Export Chart 1 (SVD Spectrum & Cumulative Energy) and Chart 2 (Truncated SVD Recovery)."""
    plt = LightGCNDataLoader._import_pyplot(show=show)
    os.makedirs(plot_dir, exist_ok=True)

    dataset = report["dataset"]
    svd = report["svd_stats"]
    delta_all = svd["delta_all"]
    d = delta_all["dim"]
    ranks_x = np.arange(1, d + 1)

    r_80 = delta_all["r_80"]
    r_90 = delta_all["r_90"]
    r_95 = delta_all["r_95"]
    eff_rank = delta_all["effective_rank"]
    stable_rank = delta_all["stable_rank"]

    curve_specs = [
        ("delta_all", f"ΔE^(0) All (r90={r_90}/{d})", "#d62728", "-", 2.4),
        ("delta_user", f"ΔE_U^(0) User (r90={svd['delta_user']['r_90']}/{d})", "#ff7f0e", "-", 1.7),
        ("delta_item", f"ΔE_I^(0) Item (r90={svd['delta_item']['r_90']}/{d})", "#2ca02c", "-", 1.7),
        ("base_e0", f"E^(0)_pre Base (r90={svd['base_e0']['r_90']}/{d})", "#1f77b4", "--", 1.8),
        ("random_control", f"Random Matrix (r90={svd['random_control']['r_90']}/{d})", "#7f7f7f", ":", 1.6),
    ]

    # ---------- Chart 1: Singular Value Spectrum & Cumulative Explained Energy ----------
    fig1, (ax_sv, ax_cum) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=180)

    # Left panel: Normalized Singular Values (log scale)
    ax_sv.axvspan(1, r_90, color="#d62728", alpha=0.12, label=f"90% energy subspace (r=1..{r_90})")
    for key, label, color, ls, lw in curve_specs:
        sv_vals = np.maximum(np.asarray(svd[key]["normalized_sv"], dtype=float), 1e-8)
        ax_sv.plot(ranks_x, sv_vals, color=color, linestyle=ls, linewidth=lw, label=label)
    ax_sv.axvline(r_90, color="#d62728", linestyle="--", linewidth=1.3)
    ax_sv.set_yscale("log")
    ax_sv.set_xlim(1, d)
    ax_sv.set_xlabel("Singular Direction Index k")
    ax_sv.set_ylabel("Normalized Singular Value (σ_k / σ_1, log)")
    ax_sv.set_title("Normalized Singular Value Spectrum")
    ax_sv.grid(True, which="both", alpha=0.25)
    ax_sv.legend(fontsize=8, loc="upper right")

    callout_text = (
        f"ΔE^(0) Intrinsic Rank Summary (d={d}):\n"
        f"• r_80 = {r_80} dims ({100.0 * r_80 / d:.1f}%)\n"
        f"• r_90 = {r_90} dims ({100.0 * r_90 / d:.1f}%)\n"
        f"• r_95 = {r_95} dims ({100.0 * r_95 / d:.1f}%)\n"
        f"• Effective Rank = {eff_rank:.2f}\n"
        f"• Stable Rank    = {stable_rank:.2f}"
    )
    ax_sv.text(
        0.04,
        0.05,
        callout_text,
        transform=ax_sv.transAxes,
        fontsize=8.5,
        family="monospace",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fff8f6", "edgecolor": "#d62728", "alpha": 0.92},
    )

    # Right panel: Cumulative Explained Energy (%)
    ax_cum.axvspan(1, r_90, color="#d62728", alpha=0.12)
    for key, label, color, ls, lw in curve_specs:
        cum_pct = np.asarray(svd[key]["cum_energy"], dtype=float) * 100.0
        ax_cum.plot(ranks_x, cum_pct, color=color, linestyle=ls, linewidth=lw, label=label)

    delta_cum_pct = np.asarray(delta_all["cum_energy"], dtype=float) * 100.0
    threshold_specs = [
        (80.0, r_80, "#ff9896", (6, -12)),
        (90.0, r_90, "#d62728", (6, -12)),
        (95.0, r_95, "#8c1d18", (6, -14)),
    ]
    for thr_pct, r_thr, t_color, text_offset in threshold_specs:
        y_val = float(delta_cum_pct[r_thr - 1])
        ax_cum.axhline(thr_pct, color=t_color, linestyle="--", linewidth=0.9, alpha=0.7)
        ax_cum.vlines(r_thr, 0.0, y_val, color=t_color, linestyle="--", linewidth=1.0, alpha=0.8)
        ax_cum.scatter([r_thr], [y_val], color=t_color, zorder=6, s=38)
        ax_cum.annotate(
            f"r_{int(thr_pct)} = {r_thr} dims",
            xy=(r_thr, y_val),
            xytext=text_offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=t_color,
        )

    ax_cum.set_xlim(1, d)
    ax_cum.set_ylim(0, 103)
    ax_cum.set_xlabel("Number of Principal Singular Directions r")
    ax_cum.set_ylabel("Cumulative Explained Energy η(r) (%)")
    ax_cum.set_title("Cumulative Energy & Dominant Subspace Dimensions")
    ax_cum.grid(True, alpha=0.25)
    ax_cum.legend(fontsize=8, loc="lower right")

    fig1.suptitle(
        f"SVD Low-Rank Evidence on LightGCN ΔE^(0) — {dataset} "
        f"(λ_div={report['config']['lambda_div']}, ft_epochs={report['config']['ft_epochs']})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig1.tight_layout(rect=[0, 0, 1, 0.94])
    spectrum_path = os.path.join(plot_dir, f"svd_spectrum_{dataset}.png")
    fig1.savefig(spectrum_path, dpi=180)
    if not show:
        plt.close(fig1)

    # ---------- Chart 2: Truncated SVD Recovery & Accuracy-Diversity Trajectory ----------
    rec_rows = report["recovery_metrics"]
    primary_k = report["config"]["topks"][0]
    ranks = [row["rank"] for row in rec_rows]
    recalls = [row["recall"][0] for row in rec_rows]
    ndcgs = [row["ndcg"][0] for row in rec_rows]
    ilds = [row["ild"][0] for row in rec_rows]

    fig2, (ax_rec, ax_traj) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)

    # Left panel: Dual Y-axis performance vs truncated rank r
    ax_rec.axvspan(0, r_90, color="#d62728", alpha=0.10, label=f"r ≤ r_90 ({r_90} dims)")
    ax_rec.axvline(r_90, color="#d62728", linestyle="--", linewidth=1.2)
    l1 = ax_rec.plot(ranks, recalls, marker="o", linewidth=2.0, color="#1f77b4", label=f"Recall@{primary_k}")
    l2 = ax_rec.plot(ranks, ndcgs, marker="s", linewidth=1.8, color="#2ca02c", label=f"NDCG@{primary_k}")
    ax_rec.axhline(recalls[0], color="#1f77b4", linestyle=":", linewidth=1.0, alpha=0.6)
    ax_rec.axhline(recalls[-1], color="#1f77b4", linestyle="-.", linewidth=1.0, alpha=0.6)
    ax_rec.set_xlabel("Truncated SVD Rank r")
    ax_rec.set_ylabel(f"Recall@{primary_k} / NDCG@{primary_k}")
    ax_rec.set_title("Performance Recovery via Truncated SVD ΔE^(0)_r")
    ax_rec.grid(True, alpha=0.25)

    ax_ild = ax_rec.twinx()
    l3 = ax_ild.plot(
        ranks, ilds, marker="^", linestyle="--", linewidth=2.0, color="#d62728", label=f"ILD@{primary_k} (Diversity)"
    )
    ax_ild.axhline(ilds[0], color="#d62728", linestyle=":", linewidth=1.0, alpha=0.5)
    ax_ild.axhline(ilds[-1], color="#d62728", linestyle="-.", linewidth=1.0, alpha=0.5)
    ax_ild.set_ylabel(f"ILD@{primary_k} (Diversity)", color="#d62728")
    ax_ild.tick_params(axis="y", labelcolor="#d62728")

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax_rec.legend(lines, labels, fontsize=8, loc="best")

    # Right panel: Accuracy-Diversity Trade-off Trajectory across rank r
    ax_traj.plot(recalls, ilds, color="#555555", linewidth=1.6, zorder=2)
    ax_traj.scatter(recalls, ilds, color="#1f77b4", s=45, zorder=3)

    nearest_r90_idx = int(np.argmin([abs(r - r_90) for r in ranks]))
    highlight_map = {
        0: ("#2ca02c", f"r=0 (Pretrained)"),
        nearest_r90_idx: ("#ff7f0e", f"r={ranks[nearest_r90_idx]} (~r_90={r_90})"),
        len(ranks) - 1: ("#d62728", f"r={ranks[-1]} (Full FT)"),
    }
    for idx, (rx, iy) in enumerate(zip(recalls, ilds)):
        if idx in highlight_map:
            h_color, h_label = highlight_map[idx]
            ax_traj.scatter([rx], [iy], color=h_color, s=95, zorder=5, edgecolors="black", linewidths=0.8)
            ax_traj.annotate(
                h_label,
                xy=(rx, iy),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=h_color,
            )
        else:
            ax_traj.annotate(
                f"r={ranks[idx]}",
                xy=(rx, iy),
                xytext=(5, -9),
                textcoords="offset points",
                fontsize=8,
                color="#333333",
            )

    ax_traj.set_xlabel(f"Recall@{primary_k} (Accuracy)")
    ax_traj.set_ylabel(f"ILD@{primary_k} (Diversity)")
    ax_traj.set_title("Accuracy–Diversity Trade-off Trajectory by Rank r")
    ax_traj.grid(True, alpha=0.25)

    fig2.suptitle(
        f"Truncated SVD Reconstruction Quality — {dataset} (r_90={r_90}/{d})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    recovery_path = os.path.join(plot_dir, f"svd_recovery_{dataset}.png")
    fig2.savefig(recovery_path, dpi=180)
    if not show:
        plt.close(fig2)

    if show:
        plt.show()
        plt.close("all")

    print("Saved SVD analysis plots:")
    print(f"  - {spectrum_path}")
    print(f"  - {recovery_path}")
    return [spectrum_path, recovery_path]


def analyze_delta_w_svd(
    dataset_name="gowalla",
    data_root=DEFAULT_DATA_ROOT,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    emb_path=None,
    run_id=None,
    tag="best",
    ft_epochs=10,
    lr=1e-3,
    decay=1e-4,
    bpr_batch_size=4096,
    bpr_weight=1.0,
    lambda_div=1.0,
    div_users_per_batch=128,
    candidate_size=50,
    temperature=1.0,
    score_mode="softmax",
    topks=None,
    eval_ranks=None,
    test_u_batch_size=256,
    seed=2020,
    plot_dir=DEFAULT_PLOT_DIR,
    report_dir=DEFAULT_REPORT_DIR,
    show_plots=False,
):
    """Fine-tune LightGCN with Cosine Diversity Loss, run SVD on ΔE^(0), and export 2 report charts."""
    topks = list(topks) if topks is not None else [20]
    LightGCNTrainer._set_seed(seed)

    store = EmbeddingWeightStore(store_dir=embedding_dir)
    loaded = store.load(path=emb_path, run_id=run_id, dataset_name=dataset_name, tag=tag, device="cpu")
    meta = loaded.get("metadata", {})
    n_layers = int(meta.get("n_layers", 3))
    latent_dim = int(loaded["embedding_user"].shape[1])

    data_path = os.path.join(data_root, dataset_name)
    loader = LightGCNDataLoader(data_path=data_path, dataset_name=dataset_name)
    device = loader.device

    model = LightGCN(dataset=loader, latent_dim=latent_dim, n_layers=n_layers).to(device)
    store.load_into_model(model, path=emb_path, run_id=run_id, dataset_name=dataset_name, tag=tag, freeze=False)

    if not model.dropout and not model.A_split and model.Graph.layout != torch.sparse_csr:
        model.Graph = model.Graph.to_sparse_csr()

    u_pre = model.embedding_user.weight.detach().cpu().clone()
    i_pre = model.embedding_item.weight.detach().cpu().clone()
    e0_pre = torch.cat([u_pre, i_pre], dim=0)

    # Compute fixed reference propagated item embeddings from E^(0)_pre for cheat-proof ILD@K.
    model.eval()
    with torch.no_grad():
        _, ref_item_emb = model.computer()
        ref_item_emb = ref_item_emb.detach().cpu().clone()

    print(
        f"\n========== Fine-tuning '{dataset_name}' (ft_epochs={ft_epochs}, "
        f"bpr_weight={bpr_weight}, lambda_div={lambda_div}, mode={score_mode}) =========="
    )
    ft_logs = finetune_with_diversity(
        model=model,
        loader=loader,
        ft_epochs=ft_epochs,
        lr=lr,
        decay=decay,
        bpr_batch_size=bpr_batch_size,
        bpr_weight=bpr_weight,
        lambda_div=lambda_div,
        div_users_per_batch=div_users_per_batch,
        candidate_size=candidate_size,
        temperature=temperature,
        score_mode=score_mode,
    )

    u_new = model.embedding_user.weight.detach().cpu().clone()
    i_new = model.embedding_item.weight.detach().cpu().clone()
    delta_u = u_new - u_pre
    delta_i = i_new - i_pre
    delta_e0 = torch.cat([delta_u, delta_i], dim=0)

    print("\n========== Computing SVD & Intrinsic-Rank Statistics ==========")
    u_svd, s_svd, vh_svd = torch.linalg.svd(delta_e0.to(torch.float64), full_matrices=False)
    rng_gen = torch.Generator(device="cpu").manual_seed(seed)
    random_ctrl = torch.randn(e0_pre.shape, generator=rng_gen, dtype=torch.float64)

    svd_stats = {
        "delta_all": compute_svd_stats(delta_e0),
        "delta_user": compute_svd_stats(delta_u),
        "delta_item": compute_svd_stats(delta_i),
        "base_e0": compute_svd_stats(e0_pre),
        "random_control": compute_svd_stats(random_ctrl),
    }

    if eval_ranks is None:
        raw_ranks = [0, 1, 2, 4, 8, 16, 32, latent_dim]
    else:
        raw_ranks = list(eval_ranks)
    clean_ranks = sorted({r for r in raw_ranks if 0 <= r <= latent_dim})
    if latent_dim not in clean_ranks:
        clean_ranks.append(latent_dim)

    recovery_metrics = []
    n_users = loader.n_users
    print("\n========== Evaluating Truncated SVD Recovery ==========")
    for r in clean_ranks:
        if r == 0:
            e0_rec = e0_pre
        elif r == latent_dim:
            e0_rec = e0_pre + delta_e0
        else:
            delta_r = (u_svd[:, :r] * s_svd[:r].unsqueeze(0)) @ vh_svd[:r, :]
            e0_rec = e0_pre + delta_r.to(e0_pre.dtype)

        with torch.no_grad():
            model.embedding_user.weight.copy_(e0_rec[:n_users].to(device))
            model.embedding_item.weight.copy_(e0_rec[n_users:].to(device))

        metrics = evaluate_accuracy_and_diversity(
            model=model,
            loader=loader,
            ref_item_emb=ref_item_emb,
            topks=topks,
            test_u_batch_size=test_u_batch_size,
            candidate_size=candidate_size,
            temperature=temperature,
            score_mode=score_mode,
        )
        metrics["rank"] = int(r)
        recovery_metrics.append(metrics)
        print(
            f"  [rank={r:2d}] Recall@{topks[0]}={metrics['recall'][0]:.6f} | "
            f"NDCG@{topks[0]}={metrics['ndcg'][0]:.6f} | "
            f"ILD@{topks[0]}={metrics['ild'][0]:.6f} | DivLoss={metrics['div_loss']:.6f}"
        )

    da = svd_stats["delta_all"]
    print("\n==================== SVD INTRINSIC RANK SUMMARY ====================")
    print(f"Dataset={dataset_name}, d={latent_dim}, ||ΔE^(0)||_F={da['frobenius_norm']:.4f}")
    print(
        f"ΔE^(0) All  : r_80={da['r_80']}, r_90={da['r_90']}, r_95={da['r_95']}, "
        f"r_99={da['r_99']}, eff_rank={da['effective_rank']:.2f}, stable_rank={da['stable_rank']:.2f}"
    )
    print(
        f"E^(0)_pre   : r_80={svd_stats['base_e0']['r_80']}, r_90={svd_stats['base_e0']['r_90']}, "
        f"r_95={svd_stats['base_e0']['r_95']}, eff_rank={svd_stats['base_e0']['effective_rank']:.2f}"
    )
    print(
        f"Random Ctrl : r_80={svd_stats['random_control']['r_80']}, r_90={svd_stats['random_control']['r_90']}, "
        f"r_95={svd_stats['random_control']['r_95']}, eff_rank={svd_stats['random_control']['effective_rank']:.2f}"
    )
    print("====================================================================")

    report = {
        "dataset": dataset_name,
        "source_metadata": meta,
        "config": {
            "ft_epochs": ft_epochs,
            "lr": lr,
            "decay": decay,
            "bpr_batch_size": bpr_batch_size,
            "bpr_weight": bpr_weight,
            "lambda_div": lambda_div,
            "div_users_per_batch": div_users_per_batch,
            "candidate_size": candidate_size,
            "temperature": temperature,
            "score_mode": score_mode,
            "topks": topks,
            "eval_ranks": clean_ranks,
            "seed": seed,
        },
        "finetune_logs": ft_logs,
        "svd_stats": svd_stats,
        "recovery_metrics": recovery_metrics,
    }

    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"svd_report_{dataset_name}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved SVD JSON report -> {report_path}")

    plot_paths = _plot_svd_reports(report, plot_dir=plot_dir, show=show_plots)
    report["report_path"] = report_path
    report["plot_paths"] = plot_paths

    del model, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report


def parse_args():
    """Parse CLI arguments for Cosine Diversity fine-tuning and SVD analysis."""
    parser = argparse.ArgumentParser(description="Analyze low-rank structure of ΔE^(0) via SVD.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gowalla",
        choices=["gowalla", "amazon-book", "yelp2018"],
        help="Target dataset (default: gowalla).",
    )
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT, help="Datasets root directory.")
    parser.add_argument("--emb_dir", type=str, default=DEFAULT_EMBEDDING_DIR, help="Archived embeddings directory.")
    parser.add_argument("--emb_path", type=str, default=None, help="Explicit path to archived .pt embedding file.")
    parser.add_argument("--run_id", type=str, default=None, help="Specific run_id in index.json (e.g. run_001).")
    parser.add_argument("--tag", type=str, default="best", help="Snapshot tag to load (default: best).")
    parser.add_argument("--ft_epochs", type=int, default=10, help="Number of fine-tuning epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate for fine-tuning.")
    parser.add_argument("--decay", type=float, default=1e-4, help="L2 regularization weight.")
    parser.add_argument("--bpr_batch", type=int, default=4096, help="Minibatch size for BPR + diversity.")
    parser.add_argument("--bpr_weight", type=float, default=1.0, help="Weight on BPR loss.")
    parser.add_argument("--lambda_div", type=float, default=1.0, help="Weight on Cosine Diversity loss.")
    parser.add_argument("--div_users", type=int, default=128, help="Unique users sampled per batch for L_div.")
    parser.add_argument("--cand_size", type=int, default=50, help="Top-C candidate list size |I_u| for L_div.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature scaling for y_hat.")
    parser.add_argument(
        "--score_mode",
        type=str,
        default="softmax",
        choices=["softmax", "sigmoid"],
        help="Score normalization mode for y_hat_{ui} (default: softmax).",
    )
    parser.add_argument("--topks", type=str, default="[20]", help="Top-K list for evaluation, e.g. '[20]'.")
    parser.add_argument(
        "--eval_ranks",
        type=str,
        default="[0, 1, 2, 4, 8, 16, 32, 64]",
        help="Truncated SVD ranks to evaluate.",
    )
    parser.add_argument("--testbatch", type=int, default=256, help="User batch size during evaluation.")
    parser.add_argument("--seed", type=int, default=2020, help="Random seed.")
    parser.add_argument("--plot_dir", type=str, default=DEFAULT_PLOT_DIR, help="Output directory for PNG charts.")
    parser.add_argument("--report_dir", type=str, default=DEFAULT_REPORT_DIR, help="Output directory for JSON report.")
    parser.add_argument("--show_plots", action="store_true", help="Display plots interactively after saving.")

    args = parser.parse_args()
    args.topks = ast.literal_eval(args.topks)
    args.eval_ranks = ast.literal_eval(args.eval_ranks)
    return args


def main():
    """CLI entrypoint."""
    args = parse_args()
    analyze_delta_w_svd(
        dataset_name=args.dataset,
        data_root=args.data_root,
        embedding_dir=args.emb_dir,
        emb_path=args.emb_path,
        run_id=args.run_id,
        tag=args.tag,
        ft_epochs=args.ft_epochs,
        lr=args.lr,
        decay=args.decay,
        bpr_batch_size=args.bpr_batch,
        bpr_weight=args.bpr_weight,
        lambda_div=args.lambda_div,
        div_users_per_batch=args.div_users,
        candidate_size=args.cand_size,
        temperature=args.temperature,
        score_mode=args.score_mode,
        topks=args.topks,
        eval_ranks=args.eval_ranks,
        test_u_batch_size=args.testbatch,
        seed=args.seed,
        plot_dir=args.plot_dir,
        report_dir=args.report_dir,
        show_plots=args.show_plots,
    )


if __name__ == "__main__":
    main()
