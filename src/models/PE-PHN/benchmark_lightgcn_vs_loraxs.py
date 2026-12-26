"""Fair benchmark comparing Pure LightGCN vs LightGCN + LoRA-XS from the same pretrained checkpoint."""

import argparse
import ast
import gc
import json
import math
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD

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
DEFAULT_RUN_BY_DATASET = {
    "gowalla": "run_001",
    "amazon-book": "run_002",
}


class LoRA_xs(nn.Module):
    """Low-Rank Adaptation with eXtremely Small number of parameters (user's architecture)."""

    def __init__(
        self,
        pretrained_weight,
        alpha: float = 1.0,
        rank: int = 16,
        normalize_sigma: bool = False,
        random_state: int = 2020,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.rank = int(rank)
        self.scaling = self.alpha / self.rank
        self.normalize_sigma = bool(normalize_sigma)

        if not (1 <= self.rank <= min(pretrained_weight.shape)):
            raise ValueError(
                f"rank={self.rank} must be in [1, {min(pretrained_weight.shape)}] "
                f"for weight shape {tuple(pretrained_weight.shape)}."
            )

        w_cpu = pretrained_weight.detach().cpu().clone()
        self.register_buffer("pretrained_weight", w_cpu.clone())

        truncated = TruncatedSVD(
            n_components=self.rank,
            algorithm="randomized",
            random_state=random_state,
        )
        u_sigma = truncated.fit_transform(w_cpu.numpy())
        v_t = truncated.components_
        sigma_0 = float(truncated.singular_values_[0]) if len(truncated.singular_values_) > 0 else 1.0
        if self.normalize_sigma and sigma_0 > 0.0:
            u_sigma = u_sigma / sigma_0

        self.register_buffer("lora_A", torch.tensor(u_sigma, dtype=pretrained_weight.dtype))
        self.register_buffer("lora_B", torch.tensor(v_t, dtype=pretrained_weight.dtype))
        self.R_matrix = nn.Parameter(
            torch.normal(
                mean=0.0,
                std=1e-5,
                size=(self.rank, self.rank),
                dtype=pretrained_weight.dtype,
            )
        )

    def forward(self):
        result = torch.matmul(self.lora_A, torch.matmul(self.R_matrix, self.lora_B)) * self.scaling
        return self.pretrained_weight + result


def _sync_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_cuda_stats(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _grad_l2_norm(parameters):
    sq_sum = 0.0
    for p in parameters:
        if p.grad is not None:
            g_norm = float(p.grad.detach().norm(2).item())
            if math.isfinite(g_norm):
                sq_sum += g_norm * g_norm
            else:
                return float("nan")
    return math.sqrt(sq_sum)


def _evaluate_model(model, loader, topks, test_u_batch_size=256):
    """Cached single-propagation Top-K evaluation on the full test user set."""
    model.eval()
    device = model.embedding_user.weight.device
    test_dict = loader.testDict
    users = list(test_dict.keys())
    n_users = len(users)
    max_k = max(topks)

    sums = {
        "precision": np.zeros(len(topks), dtype=np.float64),
        "recall": np.zeros(len(topks), dtype=np.float64),
        "ndcg": np.zeros(len(topks), dtype=np.float64),
    }

    with torch.no_grad():
        all_users, all_items = model.computer()
        k_eval = min(max_k, all_items.size(0))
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

            _, top_indices = torch.topk(rating, k=k_eval)
            batch_metrics = LightGCNTrainer._compute_metrics_batch(
                ground_true, top_indices.cpu().numpy(), topks
            )
            for key in ("precision", "recall", "ndcg"):
                sums[key] += batch_metrics[key]

    results = {
        "precision": (sums["precision"] / float(n_users)).tolist(),
        "recall": (sums["recall"] / float(n_users)).tolist(),
        "ndcg": (sums["ndcg"] / float(n_users)).tolist(),
    }
    results["f1"] = [
        LightGCNTrainer._compute_f1(p, r) for p, r in zip(results["precision"], results["recall"])
    ]
    return results


def _build_base_model(loader, store, run_id, tag, dataset, device, use_csr):
    model = LightGCN(loader, latent_dim=64, n_layers=3, dropout=False).to(device)
    meta = store.load_into_model(
        model,
        run_id=run_id,
        dataset_name=dataset,
        tag=tag,
        freeze=False,
    )
    if use_csr and not model.dropout and not model.A_split and model.Graph.layout != torch.sparse_csr:
        model.Graph = model.Graph.to_sparse_csr()
    return model, meta


def _compute_drift_fro(u_curr, i_curr, u_init, i_init):
    with torch.no_grad():
        du = float((u_curr - u_init).norm("fro").item())
        di = float((i_curr - i_init).norm("fro").item())
    return math.sqrt(du * du + di * di)


def _new_history():
    return {
        "train_epoch": [],
        "epoch_time_s": [],
        "eval_time_s": [],
        "bpr_loss": [],
        "reg_loss": [],
        "total_loss": [],
        "grad_norm": [],
        "eval_epoch": [],
        "precision": [],
        "recall": [],
        "ndcg": [],
        "f1": [],
        "delta_fro_norm": [],
    }


def _record_eval(history, epoch, res, eval_time_s, drift_fro):
    history["eval_epoch"].append(epoch)
    history["eval_time_s"].append(float(eval_time_s))
    history["precision"].append(res["precision"][0])
    history["recall"].append(res["recall"][0])
    history["ndcg"].append(res["ndcg"][0])
    history["f1"].append(res["f1"][0])
    history["delta_fro_norm"].append(float(drift_fro))


def _summarize_run(name, history, trainable_params, base_params, peak_vram_mb, total_wall_s, topk):
    epoch_times = np.array(history["epoch_time_s"], dtype=np.float64)
    total_train_s = float(epoch_times.sum()) if len(epoch_times) else 0.0
    avg_epoch_s = float(epoch_times.mean()) if len(epoch_times) else 0.0
    std_epoch_s = float(epoch_times.std()) if len(epoch_times) else 0.0
    total_eval_s = float(sum(history["eval_time_s"]))

    recalls = history["recall"]
    best_idx = int(np.argmax(recalls)) if recalls else 0
    return {
        "name": name,
        "trainable_params": int(trainable_params),
        "base_params": int(base_params),
        "param_ratio_pct": float(trainable_params / base_params * 100.0),
        "total_train_time_s": total_train_s,
        "avg_epoch_time_s": avg_epoch_s,
        "std_epoch_time_s": std_epoch_s,
        "total_eval_time_s": total_eval_s,
        "total_wall_time_s": float(total_wall_s),
        "peak_vram_mb": float(peak_vram_mb),
        "final_loss": float(history["total_loss"][-1]) if history["total_loss"] else float("nan"),
        "min_loss": float(np.nanmin(history["total_loss"])) if history["total_loss"] else float("nan"),
        "epoch0": {
            f"recall@{topk}": history["recall"][0],
            f"ndcg@{topk}": history["ndcg"][0],
            f"precision@{topk}": history["precision"][0],
            f"f1@{topk}": history["f1"][0],
        },
        "best": {
            "epoch": int(history["eval_epoch"][best_idx]),
            f"recall@{topk}": history["recall"][best_idx],
            f"ndcg@{topk}": history["ndcg"][best_idx],
            f"precision@{topk}": history["precision"][best_idx],
            f"f1@{topk}": history["f1"][best_idx],
        },
        "final": {
            "epoch": int(history["eval_epoch"][-1]),
            f"recall@{topk}": history["recall"][-1],
            f"ndcg@{topk}": history["ndcg"][-1],
            f"precision@{topk}": history["precision"][-1],
            f"f1@{topk}": history["f1"][-1],
            "delta_fro_norm": history["delta_fro_norm"][-1],
        },
    }


def run_benchmark_model(
    mode,
    loader,
    store,
    args,
    device,
):
    """Train either 'pure' LightGCN or 'loraxs' LightGCN under strictly matched settings."""
    is_lora = mode == "loraxs"
    label = "LightGCN + LoRA-XS" if is_lora else "Pure LightGCN"
    k_main = args.topks[0]

    print(f"\n{'=' * 72}")
    print(f"RUNNING: {label}")
    print(f"{'=' * 72}")

    _reset_cuda_stats(device)
    wall_start = time.perf_counter()

    model, meta = _build_base_model(
        loader=loader,
        store=store,
        run_id=args.run_id,
        tag=args.tag,
        dataset=args.dataset,
        device=device,
        use_csr=args.use_csr,
    )
    base_params = model.embedding_user.weight.numel() + model.embedding_item.weight.numel()
    base_u_init = model.embedding_user.weight.detach().clone()
    base_i_init = model.embedding_item.weight.detach().clone()

    if is_lora:
        # Freeze base LightGCN weights
        model.embedding_user.weight.requires_grad_(False)
        model.embedding_item.weight.requires_grad_(False)

        lora_user = LoRA_xs(
            pretrained_weight=base_u_init.cpu(),
            alpha=args.alpha,
            rank=args.rank,
            normalize_sigma=args.normalize_sigma,
            random_state=args.seed,
        ).to(device)
        lora_item = LoRA_xs(
            pretrained_weight=base_i_init.cpu(),
            alpha=args.alpha,
            rank=args.rank,
            normalize_sigma=args.normalize_sigma,
            random_state=args.seed,
        ).to(device)
        trainable_params_list = list(lora_user.parameters()) + list(lora_item.parameters())
    else:
        lora_user = None
        lora_item = None
        trainable_params_list = [p for p in model.parameters() if p.requires_grad]

    trainable_params = sum(p.numel() for p in trainable_params_list)
    print(
        f"[{label}] run_id={meta.get('run_id')} | trainable={trainable_params:,} / {base_params:,} "
        f"({trainable_params / base_params * 100.0:.4f}%) | batch_size={args.batch_size} | lr={args.lr}"
    )

    optimizer = torch.optim.Adam(trainable_params_list, lr=args.lr)
    history = _new_history()

    def _eval_current():
        _sync_cuda(device)
        t_ev = time.perf_counter()
        if is_lora:
            lora_user.eval()
            lora_item.eval()
            try:
                with torch.no_grad():
                    eff_u = lora_user()
                    eff_i = lora_item()
                    drift = _compute_drift_fro(eff_u, eff_i, base_u_init, base_i_init)
                    model.embedding_user.weight.copy_(eff_u)
                    model.embedding_item.weight.copy_(eff_i)
                    res = _evaluate_model(model, loader, args.topks, args.test_u_batch_size)
            finally:
                with torch.no_grad():
                    model.embedding_user.weight.copy_(base_u_init)
                    model.embedding_item.weight.copy_(base_i_init)
        else:
            drift = _compute_drift_fro(
                model.embedding_user.weight,
                model.embedding_item.weight,
                base_u_init,
                base_i_init,
            )
            res = _evaluate_model(model, loader, args.topks, args.test_u_batch_size)
        _sync_cuda(device)
        return res, time.perf_counter() - t_ev, drift

    # Epoch 0 evaluation (exact starting checkpoint baseline)
    res0, ev_t0, drift0 = _eval_current()
    _record_eval(history, 0, res0, ev_t0, drift0)
    print(
        f"[{label}][Epoch   0] Recall@{k_main}={res0['recall'][0]:.4f} | NDCG@{k_main}={res0['ndcg'][0]:.4f} | "
        f"Prec@{k_main}={res0['precision'][0]:.4f} | F1@{k_main}={res0['f1'][0]:.4f} | drift={drift0:.4f}"
    )

    # Strictly identical RNG seed right before training so both models see identical BPR triples & shuffles
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    nan_warned = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        if is_lora:
            lora_user.train()
            lora_item.train()

        _sync_cuda(device)
        t_ep_start = time.perf_counter()

        triples = loader.sample_bpr_triples()
        users_t = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
        pos_t = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
        neg_t = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

        perm = torch.randperm(len(users_t), device=device)
        users_t = users_t[perm]
        pos_t = pos_t[perm]
        neg_t = neg_t[perm]

        n_batches = max(1, (len(users_t) + args.batch_size - 1) // args.batch_size)
        sum_bpr = 0.0
        sum_reg = 0.0
        sum_tot = 0.0
        sum_gnorm = 0.0

        for start in range(0, len(users_t), args.batch_size):
            end = start + args.batch_size
            batch_u = users_t[start:end]
            batch_pos = pos_t[start:end]
            batch_neg = neg_t[start:end]

            if is_lora:
                eff_u = lora_user()
                eff_i = lora_item()
                delta_emb = torch.cat(
                    [eff_u - lora_user.pretrained_weight, eff_i - lora_item.pretrained_weight],
                    dim=0,
                )
                all_users, all_items = model.computer(delta_emb=delta_emb)
                u_ego = eff_u[batch_u]
                pos_ego = eff_i[batch_pos]
                neg_ego = eff_i[batch_neg]
            else:
                all_users, all_items = model.computer()
                u_ego = model.embedding_user(batch_u)
                pos_ego = model.embedding_item(batch_pos)
                neg_ego = model.embedding_item(batch_neg)

            u_emb = all_users[batch_u]
            pos_emb = all_items[batch_pos]
            neg_emb = all_items[batch_neg]

            pos_scores = torch.sum(u_emb * pos_emb, dim=1)
            neg_scores = torch.sum(u_emb * neg_emb, dim=1)
            l_bpr = torch.mean(F.softplus(neg_scores - pos_scores))
            l_reg = (
                0.5
                * (u_ego.norm(2).pow(2) + pos_ego.norm(2).pow(2) + neg_ego.norm(2).pow(2))
                / float(len(batch_u))
            )
            total_loss = l_bpr + args.decay * l_reg

            optimizer.zero_grad()
            total_loss.backward()
            g_norm = _grad_l2_norm(trainable_params_list)
            optimizer.step()

            sum_bpr += float(l_bpr.item())
            sum_reg += float(l_reg.item())
            sum_tot += float(total_loss.item())
            sum_gnorm += g_norm

        _sync_cuda(device)
        ep_time_s = time.perf_counter() - t_ep_start

        avg_bpr = sum_bpr / n_batches
        avg_reg = sum_reg / n_batches
        avg_tot = sum_tot / n_batches
        avg_gnorm = sum_gnorm / n_batches

        history["train_epoch"].append(epoch)
        history["epoch_time_s"].append(ep_time_s)
        history["bpr_loss"].append(avg_bpr)
        history["reg_loss"].append(avg_reg)
        history["total_loss"].append(avg_tot)
        history["grad_norm"].append(avg_gnorm)

        if not nan_warned and not math.isfinite(avg_tot):
            nan_warned = True
            print(
                f"  [WARNING] Non-finite loss detected for {label} at epoch {epoch} "
                f"(lr={args.lr}, normalize_sigma={args.normalize_sigma})!"
            )

        if (epoch % args.eval_every == 0) or (epoch == args.epochs):
            res, ev_t, drift = _eval_current()
            _record_eval(history, epoch, res, ev_t, drift)
            print(
                f"[{label}][Epoch {epoch:3d}/{args.epochs}] ({ep_time_s:.2f}s) "
                f"Loss={avg_tot:.4f} (BPR={avg_bpr:.4f}, Reg={avg_reg:.4f}) | gnorm={avg_gnorm:.3e} | "
                f"Recall@{k_main}={res['recall'][0]:.4f} | NDCG@{k_main}={res['ndcg'][0]:.4f} | "
                f"Prec@{k_main}={res['precision'][0]:.4f} | F1@{k_main}={res['f1'][0]:.4f} | drift={drift:.4f}"
            )
        elif epoch == 1 or epoch % max(1, args.eval_every // 2) == 0:
            print(
                f"[{label}][Epoch {epoch:3d}/{args.epochs}] ({ep_time_s:.2f}s) "
                f"Loss={avg_tot:.4f} (BPR={avg_bpr:.4f}, Reg={avg_reg:.4f}) | gnorm={avg_gnorm:.3e}"
            )

    _sync_cuda(device)
    total_wall_s = time.perf_counter() - wall_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    summary = _summarize_run(
        name=label,
        history=history,
        trainable_params=trainable_params,
        base_params=base_params,
        peak_vram_mb=peak_vram_mb,
        total_wall_s=total_wall_s,
        topk=k_main,
    )

    # Free GPU tensors cleanly before running the next model
    del optimizer, lora_user, lora_item, model, base_u_init, base_i_init
    _reset_cuda_stats(device)

    return {"summary": summary, "history": history, "source_metadata": meta}


def plot_benchmark_results(pure_res, lora_res, args):
    """Save 2 publication-grade comparison figures (metrics/diagnostics + efficiency)."""
    os.makedirs(args.plot_dir, exist_ok=True)
    k_main = args.topks[0]
    hp, hl = pure_res["history"], lora_res["history"]
    sp_sum, sl_sum = pure_res["summary"], lora_res["summary"]
    run_id = pure_res["source_metadata"].get("run_id", args.run_id)

    c_pure = "#1f77b4"
    c_lora = "#d95f02"
    title_prefix = (
        f"Pure LightGCN vs LightGCN+LoRA-XS — {args.dataset} "
        f"(init={run_id}, bs={args.batch_size}, lr={args.lr}, epochs={args.epochs}, rank={args.rank})"
    )

    # =========================================================================
    # Figure 1: Losses, Ranking Metrics & Training Diagnostics (2x3)
    # =========================================================================
    fig1, axes1 = plt.subplots(2, 3, figsize=(16, 9.5), dpi=150)
    fig1.suptitle(title_prefix + "\nTraining Losses, Ranking Metrics & Diagnostics", fontsize=13, fontweight="bold")

    # (1) Total & BPR Loss
    ax = axes1[0, 0]
    ax.plot(hp["train_epoch"], hp["total_loss"], color=c_pure, linewidth=1.8, label="Pure — Total Loss")
    ax.plot(hp["train_epoch"], hp["bpr_loss"], color=c_pure, linestyle="--", alpha=0.65, label="Pure — BPR Loss")
    ax.plot(hl["train_epoch"], hl["total_loss"], color=c_lora, linewidth=1.8, label="LoRA-XS — Total Loss")
    ax.plot(hl["train_epoch"], hl["bpr_loss"], color=c_lora, linestyle="--", alpha=0.65, label="LoRA-XS — BPR Loss")
    ax.set_title("Training Loss theo Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (2)-(5) Recall, NDCG, Precision, F1
    metric_panels = [
        (0, 1, "recall", f"Recall@{k_main}"),
        (0, 2, "ndcg", f"NDCG@{k_main}"),
        (1, 0, "precision", f"Precision@{k_main}"),
        (1, 1, "f1", f"F1@{k_main}"),
    ]
    for r, c, key, mlabel in metric_panels:
        ax = axes1[r, c]
        base_val = hp[key][0]
        ax.axhline(base_val, color="gray", linestyle=":", linewidth=1.2, label=f"Init E0 ({base_val:.4f})")
        ax.plot(hp["eval_epoch"], hp[key], color=c_pure, marker="o", markersize=4, linewidth=1.8, label="Pure LightGCN")
        ax.plot(hl["eval_epoch"], hl[key], color=c_lora, marker="s", markersize=4, linewidth=1.8, label="LightGCN + LoRA-XS")
        ax.set_title(f"{mlabel} theo Epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(mlabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # (6) Gradient Norm (log scale) & Embedding Drift ||ΔE^(0)||_F
    ax = axes1[1, 2]
    ln1 = ax.plot(hp["train_epoch"], hp["grad_norm"], color=c_pure, alpha=0.8, linewidth=1.5, label="Pure Grad Norm")
    ln2 = ax.plot(hl["train_epoch"], hl["grad_norm"], color=c_lora, alpha=0.8, linewidth=1.5, label="LoRA-XS Grad Norm")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Gradient L2 Norm (log)")
    ax.grid(True, alpha=0.3)
    ax_r = ax.twinx()
    ln3 = ax_r.plot(
        hp["eval_epoch"],
        hp["delta_fro_norm"],
        color=c_pure,
        linestyle="--",
        marker="^",
        markersize=4,
        label="Pure ||ΔE⁽⁰⁾||_F",
    )
    ln4 = ax_r.plot(
        hl["eval_epoch"],
        hl["delta_fro_norm"],
        color=c_lora,
        linestyle="--",
        marker="v",
        markersize=4,
        label="LoRA-XS ||ΔE⁽⁰⁾||_F",
    )
    ax_r.set_ylabel("Embedding Drift ||ΔE⁽⁰⁾||_F")
    lines = ln1 + ln2 + ln3 + ln4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="best")
    ax.set_title("Chẩn đoán: Grad Norm & Drift ||ΔE⁽⁰⁾||_F")

    fig1.tight_layout(rect=[0, 0, 1, 0.93])
    fig1_path = os.path.join(args.plot_dir, f"benchmark_metrics_{args.dataset}.png")
    fig1.savefig(fig1_path, dpi=150)

    # =========================================================================
    # Figure 2: Efficiency, Runtime, VRAM, Params & Best Ranking Summary (2x3)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 9.5), dpi=150)
    fig2.suptitle(title_prefix + "\nExecution Time, Resource Footprint & Best Metrics Comparison", fontsize=13, fontweight="bold")

    labels = ["Pure LightGCN", "LightGCN + LoRA-XS"]
    colors = [c_pure, c_lora]
    x2 = np.arange(2)

    # (1) Total Training Time (s)
    ax = axes2[0, 0]
    tot_times = [sp_sum["total_train_time_s"], sl_sum["total_train_time_s"]]
    bars = ax.bar(x2, tot_times, color=colors, width=0.55)
    speedup = sp_sum["total_train_time_s"] / max(sl_sum["total_train_time_s"], 1e-9)
    for bar, val in zip(bars, tot_times):
        ax.annotate(f"{val:.2f}s", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Thời gian (giây)")
    ax.set_ylim(0, max(tot_times) * 1.22 if max(tot_times) > 0 else 1.0)
    ax.set_title(f"Tổng thời gian huấn luyện (Speedup: {speedup:.2f}×)")
    ax.grid(axis="y", alpha=0.3)

    # (2) Average Time per Epoch ± std
    ax = axes2[0, 1]
    avg_times = [sp_sum["avg_epoch_time_s"], sl_sum["avg_epoch_time_s"]]
    std_times = [sp_sum["std_epoch_time_s"], sl_sum["std_epoch_time_s"]]
    bars = ax.bar(x2, avg_times, yerr=std_times, capsize=6, color=colors, width=0.55)
    for bar, val, std in zip(bars, avg_times, std_times):
        ax.annotate(f"{val:.2f}±{std:.2f}s", xy=(bar.get_x() + bar.get_width() / 2, val + std), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Giây / Epoch")
    ymax = max(a + s for a, s in zip(avg_times, std_times))
    ax.set_ylim(0, ymax * 1.28 if ymax > 0 else 1.0)
    ax.set_title("Thời gian trung bình mỗi Epoch (± std)")
    ax.grid(axis="y", alpha=0.3)

    # (3) Per-Epoch Training Time Curve
    ax = axes2[0, 2]
    ax.plot(hp["train_epoch"], hp["epoch_time_s"], color=c_pure, linewidth=1.6, marker="o", markersize=2.5, label="Pure LightGCN")
    ax.plot(hl["train_epoch"], hl["epoch_time_s"], color=c_lora, linewidth=1.6, marker="s", markersize=2.5, label="LightGCN + LoRA-XS")
    ax.set_title("Thời gian thực thi từng Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Giây / Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (4) Peak GPU VRAM (MB)
    ax = axes2[1, 0]
    vrams = [sp_sum["peak_vram_mb"], sl_sum["peak_vram_mb"]]
    bars = ax.bar(x2, vrams, color=colors, width=0.55)
    for bar, val in zip(bars, vrams):
        ax.annotate(f"{val:.1f} MB", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_ylim(0, max(vrams) * 1.24 if max(vrams) > 0 else 1.0)
    ax.set_title("Bộ nhớ GPU đỉnh (Peak Allocated VRAM)")
    ax.grid(axis="y", alpha=0.3)

    # (5) Trainable Parameters (log scale)
    ax = axes2[1, 1]
    tparams = [sp_sum["trainable_params"], sl_sum["trainable_params"]]
    bars = ax.bar(x2, tparams, color=colors, width=0.55)
    ax.set_yscale("log")
    ratio = sp_sum["trainable_params"] / max(sl_sum["trainable_params"], 1)
    for bar, val, pct in zip(bars, tparams, [sp_sum["param_ratio_pct"], sl_sum["param_ratio_pct"]]):
        ax.annotate(f"{val:,}\n({pct:.4f}%)", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Số tham số huấn luyện (log)")
    ax.set_ylim(max(1, min(tparams) * 0.25), max(tparams) * 6.0)
    ax.set_title(f"Tham số Trainable (Giảm {ratio:,.0f}×)")
    ax.grid(axis="y", alpha=0.3)

    # (6) Best Ranking Metrics Comparison
    ax = axes2[1, 2]
    m_keys = [f"recall@{k_main}", f"ndcg@{k_main}", f"precision@{k_main}", f"f1@{k_main}"]
    m_labels = [f"Recall@{k_main}", f"NDCG@{k_main}", f"Prec@{k_main}", f"F1@{k_main}"]
    xm = np.arange(len(m_keys))
    w = 0.26
    vals_init = [sp_sum["epoch0"][k] for k in m_keys]
    vals_pure = [sp_sum["best"][k] for k in m_keys]
    vals_lora = [sl_sum["best"][k] for k in m_keys]

    b0 = ax.bar(xm - w, vals_init, width=w, color="#a0aec0", label="Init E0")
    b1 = ax.bar(xm, vals_pure, width=w, color=c_pure, label=f"Pure (best E{sp_sum['best']['epoch']})")
    b2 = ax.bar(xm + w, vals_lora, width=w, color=c_lora, label=f"LoRA-XS (best E{sl_sum['best']['epoch']})")
    for bars_grp in (b0, b1, b2):
        for bar in bars_grp:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.8, rotation=45)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("Score")
    max_m = max(vals_init + vals_pure + vals_lora)
    ax.set_ylim(0, max_m * 1.32 if max_m > 0 else 1.0)
    ax.set_title(f"So sánh chỉ số tốt nhất (@{k_main})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    fig2_path = os.path.join(args.plot_dir, f"benchmark_efficiency_{args.dataset}.png")
    fig2.savefig(fig2_path, dpi=150)

    if args.show:
        plt.show()
    plt.close(fig1)
    plt.close(fig2)
    return fig1_path, fig2_path


def print_summary_table(pure_sum, lora_sum, topk):
    print(f"\n{'=' * 78}")
    print(f"BENCHMARK SUMMARY — Pure LightGCN vs LightGCN + LoRA-XS")
    print(f"{'=' * 78}")
    print(f"{'Metric':<30} | {'Pure LightGCN':>20} | {'LightGCN + LoRA-XS':>20}")
    print("-" * 78)
    rows = [
        ("Trainable params", f"{pure_sum['trainable_params']:,}", f"{lora_sum['trainable_params']:,}"),
        ("Param ratio (%)", f"{pure_sum['param_ratio_pct']:.4f}%", f"{lora_sum['param_ratio_pct']:.4f}%"),
        ("Total train time (s)", f"{pure_sum['total_train_time_s']:.2f}", f"{lora_sum['total_train_time_s']:.2f}"),
        (
            "Avg time / epoch (s)",
            f"{pure_sum['avg_epoch_time_s']:.3f} ± {pure_sum['std_epoch_time_s']:.3f}",
            f"{lora_sum['avg_epoch_time_s']:.3f} ± {lora_sum['std_epoch_time_s']:.3f}",
        ),
        ("Total eval time (s)", f"{pure_sum['total_eval_time_s']:.2f}", f"{lora_sum['total_eval_time_s']:.2f}"),
        ("Total wall time (s)", f"{pure_sum['total_wall_time_s']:.2f}", f"{lora_sum['total_wall_time_s']:.2f}"),
        ("Peak GPU VRAM (MB)", f"{pure_sum['peak_vram_mb']:.2f}", f"{lora_sum['peak_vram_mb']:.2f}"),
        ("Final total loss", f"{pure_sum['final_loss']:.4f}", f"{lora_sum['final_loss']:.4f}"),
        (f"Init Recall@{topk}", f"{pure_sum['epoch0'][f'recall@{topk}']:.4f}", f"{lora_sum['epoch0'][f'recall@{topk}']:.4f}"),
        (
            f"Best Recall@{topk} (ep)",
            f"{pure_sum['best'][f'recall@{topk}']:.4f} (E{pure_sum['best']['epoch']})",
            f"{lora_sum['best'][f'recall@{topk}']:.4f} (E{lora_sum['best']['epoch']})",
        ),
        (
            f"Best NDCG@{topk} (ep)",
            f"{pure_sum['best'][f'ndcg@{topk}']:.4f} (E{pure_sum['best']['epoch']})",
            f"{lora_sum['best'][f'ndcg@{topk}']:.4f} (E{lora_sum['best']['epoch']})",
        ),
        (
            f"Best Precision@{topk} (ep)",
            f"{pure_sum['best'][f'precision@{topk}']:.4f} (E{pure_sum['best']['epoch']})",
            f"{lora_sum['best'][f'precision@{topk}']:.4f} (E{lora_sum['best']['epoch']})",
        ),
        (
            f"Best F1@{topk} (ep)",
            f"{pure_sum['best'][f'f1@{topk}']:.4f} (E{pure_sum['best']['epoch']})",
            f"{lora_sum['best'][f'f1@{topk}']:.4f} (E{lora_sum['best']['epoch']})",
        ),
        ("Final ||ΔE^(0)||_F", f"{pure_sum['final']['delta_fro_norm']:.4f}", f"{lora_sum['final']['delta_fro_norm']:.4f}"),
    ]
    for name, vp, vl in rows:
        print(f"{name:<30} | {vp:>20} | {vl:>20}")
    print("=" * 78)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fair benchmark: Pure LightGCN vs LightGCN + LoRA-XS"
    )
    parser.add_argument("--dataset", type=str, default="gowalla", choices=["gowalla", "amazon-book"])
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Archived run_id to initialize both models (default: run_001 for gowalla, run_002 for amazon-book).",
    )
    parser.add_argument("--tag", type=str, default="best", choices=["best", "final"])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--decay", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument(
        "--normalize-sigma",
        action="store_true",
        default=False,
        help="Divide U_r * Sigma_r by sigma_1 (default False to match exact notebook LoRA_xs class).",
    )
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--test-u-batch-size", type=int, default=256)
    parser.add_argument("--topks", type=str, default="[20]")
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--use-csr", dest="use_csr", action="store_true", default=True)
    parser.add_argument("--no-csr", dest="use_csr", action="store_false")
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--embedding-dir", type=str, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--plot-dir", type=str, default=DEFAULT_PLOT_DIR)
    parser.add_argument("--report-dir", type=str, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--show", action="store_true", default=False)
    args = parser.parse_args()
    args.topks = [int(k) for k in ast.literal_eval(args.topks)]
    if args.run_id is None:
        args.run_id = DEFAULT_RUN_BY_DATASET.get(args.dataset)
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmark config: {vars(args)}")
    print(f"Using device: {device}")

    data_path = os.path.join(args.data_root, args.dataset)
    loader = LightGCNDataLoader(data_path=data_path, dataset_name=args.dataset, device=device)
    store = EmbeddingWeightStore(args.embedding_dir)

    pure_res = run_benchmark_model("pure", loader, store, args, device)
    lora_res = run_benchmark_model("loraxs", loader, store, args, device)

    print_summary_table(pure_res["summary"], lora_res["summary"], args.topks[0])

    os.makedirs(args.report_dir, exist_ok=True)
    report_path = os.path.join(args.report_dir, f"benchmark_lightgcn_vs_loraxs_{args.dataset}.json")
    report = {
        "config": {k: v for k, v in vars(args).items()},
        "device": str(device),
        "pure_lightgcn": pure_res,
        "loraxs_lightgcn": lora_res,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    fig1_path, fig2_path = plot_benchmark_results(pure_res, lora_res, args)

    print("\nSaved benchmark artifacts:")
    print(f"  - Report:  {report_path}")
    print(f"  - Plots 1: {fig1_path}")
    print(f"  - Plots 2: {fig2_path}")


if __name__ == "__main__":
    main()
