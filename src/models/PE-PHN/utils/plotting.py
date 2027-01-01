"""Publication-grade 300-DPI plotting routines for PE-PHN Experiment #1."""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_style():
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFD",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def _plot_sigmoid_audit(report: Dict, plot_dir: Path):
    base_raw = report["base_lightgcn_raw"]
    base_sig = report["base_lightgcn_sigmoid"]
    pe_raw = report["pephn_raw_summary"]
    pe_sig = report["pephn_sigmoid_summary"]

    p_divs = np.array([r["p_div"] for r in pe_raw])
    sig_1_pct = np.array([r["top20_sigmoid_1_pct_mean"] for r in pe_sig])
    rec_raw = np.array([r["recall_mean"] for r in pe_raw])
    rec_sig = np.array([r["recall_mean"] for r in pe_sig])
    ild_raw = np.array([r["ild_mean"] for r in pe_raw])
    ild_sig = np.array([r["ild_mean"] for r in pe_sig])
    cov_raw = np.array([r["coverage_mean"] for r in pe_raw])
    cov_sig = np.array([r["coverage_mean"] for r in pe_sig])

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    fig.suptitle(
        "Audit: Legacy Sigmoid Top-K Saturation vs. Raw Dot-Product Ranking (Gowalla, Advisor Sec. 2.1)",
        fontsize=13.0, fontweight="bold", y=1.03,
    )

    # Panel 1: % Top-20 entries rounded to exact 1.0 in float32
    ax = axes[0]
    x_labels = ["Base"] + [f"{p:.1f}" for p in p_divs]
    x = np.arange(len(x_labels))
    sat_vals = np.concatenate([[base_sig["top20_sigmoid_1_pct"]], sig_1_pct])
    bars = ax.bar(x, sat_vals, color="#DC2626", alpha=0.86, width=0.65, label="With Sigmoid (score == 1.0)")
    ax.plot(x, np.zeros_like(sat_vals), "-o", color="#2563EB", lw=2.0, ms=4.5, label="Raw No-Sigmoid (0.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.3)
    ax.set_xlabel("Base / PE-PHN p_div")
    ax.set_ylabel("Top-20 Entries == 1.0 (%)")
    ax.set_ylim(-3, max(105, float(sat_vals.max()) * 1.15))
    ax.set_title("Float32 Sigmoid Saturation Rate")
    for b, v in zip(bars, sat_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel 2: Recall@20 Raw vs With-Sigmoid
    ax = axes[1]
    ax.plot(p_divs, rec_raw, "-o", color="#2563EB", lw=2.3, ms=5.8, label="Raw (No Sigmoid)")
    ax.plot(p_divs, rec_sig, "--s", color="#DC2626", lw=2.1, ms=5.5, label="Legacy With Sigmoid")
    ax.axhline(base_raw["recall"], color="#2563EB", ls=":", lw=1.3, alpha=0.7, label=f"Base Raw ({base_raw['recall']:.4f})")
    ax.axhline(base_sig["recall"], color="#DC2626", ls=":", lw=1.3, alpha=0.7, label=f"Base Sig ({base_sig['recall']:.4f})")
    ax.set_xlabel("Preference Weight p_div")
    ax.set_ylabel("Recall@20 (↑ better)")
    ax.set_title("Recall@20: True vs. Sigmoid-Corrupted")
    ax.legend(loc="best", frameon=True, facecolor="white", fontsize=8.0)

    # Panel 3: ILD@20 & Coverage@20 Raw vs With-Sigmoid
    ax = axes[2]
    l1, = ax.plot(p_divs, ild_raw, "-o", color="#059669", lw=2.2, ms=5.5, label="ILD Raw")
    l2, = ax.plot(p_divs, ild_sig, "--o", color="#6EE7B7", lw=2.0, ms=5.0, label="ILD Sigmoid")
    ax.set_xlabel("Preference Weight p_div")
    ax.set_ylabel("ILD@20 (↑)", color="#059669")
    ax.tick_params(axis="y", labelcolor="#059669")
    ax2 = ax.twinx()
    l3, = ax2.plot(p_divs, cov_raw, "-^", color="#EA580C", lw=2.2, ms=5.5, label="Cov Raw")
    l4, = ax2.plot(p_divs, cov_sig, "--^", color="#FDBA74", lw=2.0, ms=5.0, label="Cov Sigmoid")
    ax2.set_ylabel("Coverage@20 (↑)", color="#EA580C")
    ax2.tick_params(axis="y", labelcolor="#EA580C")
    ax.set_title("ILD@20 & Coverage@20: Raw vs. Sigmoid")
    ax.legend([l1, l2, l3, l4], ["ILD Raw", "ILD Sigmoid", "Cov Raw", "Cov Sigmoid"],
              loc="best", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(plot_dir / "01_sigmoid_vs_raw_audit.png")
    plt.close(fig)


def _plot_metrics_and_diagnostics(report: Dict, plot_dir: Path):
    base = report["base_lightgcn_raw"]
    pe = report["pephn_raw_summary"]
    hists = report["training_histories"]

    p_divs = np.array([r["p_div"] for r in pe])
    eps = hists[0]["epoch"]
    bpr_m = np.mean([h["bpr_loss"] for h in hists], axis=0)
    bpr_sd = np.std([h["bpr_loss"] for h in hists], axis=0)
    div_m = np.mean([h["div_loss"] for h in hists], axis=0)
    div_sd = np.std([h["div_loss"] for h in hists], axis=0)
    ysq_m = np.mean([h["sum_y_sq"] for h in hists], axis=0)
    ysq_sd = np.std([h["sum_y_sq"] for h in hists], axis=0)

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.6))
    fig.suptitle(
        "PE-PHN Full LightGCN Metrics & Training Diagnostics (Raw Ranking, Grad-Norm + Z-Score Div, 3 Seeds)",
        fontsize=13.2, fontweight="bold", y=0.99,
    )

    # (0, 0) Recall@20 & NDCG@20
    ax = axes[0, 0]
    ax.errorbar(p_divs, [r["recall_mean"] for r in pe], yerr=[r["recall_std"] for r in pe],
                fmt="-o", color="#2563EB", lw=2.2, capsize=3, label="Recall@20")
    ax.errorbar(p_divs, [r["ndcg_mean"] for r in pe], yerr=[r["ndcg_std"] for r in pe],
                fmt="-s", color="#7C3AED", lw=2.2, capsize=3, label="NDCG@20")
    ax.axhline(base["recall"], color="#2563EB", ls=":", lw=1.4, label=f"Base Recall ({base['recall']:.4f})")
    ax.axhline(base["ndcg"], color="#7C3AED", ls=":", lw=1.4, label=f"Base NDCG ({base['ndcg']:.4f})")
    ax.set_xlabel("Preference Weight p_div")
    ax.set_ylabel("Score (↑ better)")
    ax.set_title("Recall@20 & NDCG@20 vs. p_div")
    ax.legend(loc="best", frameon=True, facecolor="white", fontsize=8.0)

    # (0, 1) Precision@20 & F1@20
    ax = axes[0, 1]
    ax.errorbar(p_divs, [r["precision_mean"] for r in pe], yerr=[r["precision_std"] for r in pe],
                fmt="-^", color="#EA580C", lw=2.2, capsize=3, label="Precision@20")
    ax.errorbar(p_divs, [r["f1_mean"] for r in pe], yerr=[r["f1_std"] for r in pe],
                fmt="-D", color="#0284C7", lw=2.2, capsize=3, label="F1@20")
    ax.axhline(base["precision"], color="#EA580C", ls=":", lw=1.4, label=f"Base Prec ({base['precision']:.4f})")
    ax.axhline(base["f1"], color="#0284C7", ls=":", lw=1.4, label=f"Base F1 ({base['f1']:.4f})")
    ax.set_xlabel("Preference Weight p_div")
    ax.set_ylabel("Score (↑ better)")
    ax.set_title("Precision@20 & F1@20 vs. p_div")
    ax.legend(loc="best", frameon=True, facecolor="white", fontsize=8.0)

    # (0, 2) ILD@20 & Coverage@20
    ax = axes[0, 2]
    l1 = ax.errorbar(p_divs, [r["ild_mean"] for r in pe], yerr=[r["ild_std"] for r in pe],
                     fmt="-o", color="#059669", lw=2.2, capsize=3, label="ILD@20")
    ax.axhline(base["ild"], color="#059669", ls=":", lw=1.2, alpha=0.6)
    ax.set_xlabel("Preference Weight p_div")
    ax.set_ylabel("ILD@20 (↑)", color="#059669")
    ax.tick_params(axis="y", labelcolor="#059669")
    ax2 = ax.twinx()
    l2 = ax2.errorbar(p_divs, [r["coverage_mean"] for r in pe], yerr=[r["coverage_std"] for r in pe],
                      fmt="-^", color="#DC2626", lw=2.0, capsize=3, label="Coverage@20")
    ax2.axhline(base["coverage"], color="#DC2626", ls=":", lw=1.2, alpha=0.6)
    ax2.set_ylabel("Coverage@20 (↑)", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax.set_title("ILD@20 & Coverage@20 vs. p_div")
    ax.legend([l1, l2], ["ILD@20", "Coverage@20"], loc="lower center", frameon=True, facecolor="white")

    # (1, 0) Raw BPR Loss
    ax = axes[1, 0]
    ax.plot(eps, bpr_m, "-o", color="#2563EB", lw=2.0, ms=3.5, label="Raw BPR Loss")
    ax.fill_between(eps, bpr_m - bpr_sd, bpr_m + bpr_sd, color="#2563EB", alpha=0.16)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BPR Loss (softplus)")
    ax.set_title("Training BPR Loss (Mean ± Std)")
    ax.legend(loc="best", frameon=True, facecolor="white")

    # (1, 1) Z-Score Diversity Loss
    ax = axes[1, 1]
    ax.plot(eps, div_m, "-s", color="#059669", lw=2.0, ms=3.5, label="Z-Score Div Loss")
    ax.fill_between(eps, div_m - div_sd, div_m + div_sd, color="#059669", alpha=0.16)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Z-Score Cosine Div Loss")
    ax.set_title("Training Z-Score Diversity Loss (Mean ± Std)")
    ax.legend(loc="best", frameon=True, facecolor="white")

    # (1, 2) Softmax Concentration Check
    ax = axes[1, 2]
    ax.plot(eps, ysq_m, "-D", color="#DC2626", lw=2.2, ms=4.2, label=r"Mean $\sum_i \hat{y}_{ui}^2$")
    ax.fill_between(eps, ysq_m - ysq_sd, ysq_m + ysq_sd, color="#DC2626", alpha=0.16)
    ax.axhline(1.0, color="#111827", ls="--", lw=1.5, label="Collapse Shortcut (1.0)")
    ax.axhline(1.0 / 50.0, color="#059669", ls=":", lw=1.5, label="Uniform C=50 (0.02)")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\sum_i \hat{y}_{ui}^2$")
    ax.set_title(r"Softmax Concentration ($\ll 1$ = No Shortcut)")
    ax.legend(loc="center right", frameon=True, facecolor="white", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plot_dir / "02_metrics_vs_ray_and_diagnostics.png")
    plt.close(fig)


def _plot_pareto_and_hypervolume(report: Dict, plot_dir: Path):
    base = report["base_lightgcn_raw"]
    pe = report["pephn_raw_summary"]
    lin = report["linear_core_interp_summary"]
    mmr = report["mmr_c100"]
    hyb = report["hybrid_pephn_mmr"]
    hv = report["hypervolume"]

    mmr_lams = sorted(mmr.keys(), key=lambda x: -float(x))
    hyb_lams = sorted(hyb.keys(), key=lambda x: -float(x))

    pe_ild = np.array([r["ild_mean"] for r in pe])
    pe_rec = np.array([r["recall_mean"] for r in pe])
    pe_rec_sd = np.array([r["recall_std"] for r in pe])
    pe_ndcg = np.array([r["ndcg_mean"] for r in pe])
    pe_ndcg_sd = np.array([r["ndcg_std"] for r in pe])

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.suptitle(
        "Pareto Frontier & Dual-Reference 2D Hypervolume (Converged Gowalla, Raw Scores, 3 Seeds)",
        fontsize=13.4, fontweight="bold", y=0.99,
    )

    # Top row: Recall@20 vs ILD@20 & NDCG@20 vs ILD@20
    for ax_idx, (y_pe, y_pe_sd, mkey, y_base, ylabel, title) in enumerate([
        (pe_rec, pe_rec_sd, "recall", base["recall"], "Recall@20 (↑ better)", "Recall@20 vs. ILD@20"),
        (pe_ndcg, pe_ndcg_sd, "ndcg", base["ndcg"], "NDCG@20 (↑ better)", "NDCG@20 vs. ILD@20"),
    ]):
        ax = axes[0, ax_idx]
        ax.plot([mmr[l]["ild"] for l in mmr_lams], [mmr[l][mkey] for l in mmr_lams],
                "-s", color="#DC2626", lw=2.2, ms=6, label="MMR (C=100, greedy)")
        ax.plot([hyb[l]["ild"] for l in hyb_lams], [hyb[l][mkey] for l in hyb_lams],
                "-^", color="#7C3AED", lw=2.0, ms=6.2, label="Hybrid PE-PHN(0.5) + MMR")
        ax.plot(pe_ild, y_pe, "-o", color="#2563EB", lw=2.4, ms=6.5, label="PE-PHN (3 seeds ± std)")
        ax.fill_between(pe_ild, y_pe - y_pe_sd, y_pe + y_pe_sd, color="#2563EB", alpha=0.16)
        ax.plot([r["ild_mean"] for r in lin], [r[f"{mkey}_mean"] for r in lin],
                "--D", color="#059669", lw=1.6, ms=4.3, label="Linear Core Interp (R₀→R₁)")
        ax.scatter([base["ild"]], [y_base], marker="*", s=240, color="#F59E0B", edgecolor="#78350F",
                   zorder=6, label=f"Base LightGCN ({y_base:.4f}, {base['ild']:.4f})")
        ax.set_xlabel("ILD@20 on Frozen E_base (↑ more diverse)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    # Bottom row: Dedicated 2D Hypervolume bar charts (Ref 1 & Ref 2)
    methods = [
        ("pephn", "PE-PHN\n(41.8k params)", "#2563EB"),
        ("linear_interp", "Linear Core\nInterp (R₀→R₁)", "#059669"),
        ("hybrid", "Hybrid\nPE-PHN+MMR", "#7C3AED"),
        ("mmr_c100", "MMR\n(C=100, greedy)", "#DC2626"),
    ]
    for col_idx, (ref_key, hv_key, ref_label) in enumerate([
        ("ref1", "ref1_hv", f"2D Hypervolume — Ref 1 = {hv['ref1']}"),
        ("ref2", "ref2_hv", f"2D Hypervolume — Ref 2 = {hv['ref2']}"),
    ]):
        ax = axes[1, col_idx]
        vals = [hv[hv_key][mk] for mk, _, _ in methods]
        mmr_v = max(hv[hv_key]["mmr_c100"], 1e-12)
        cols = [c for _, _, c in methods]
        labels = [lb for _, lb, _ in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, color=cols, width=0.58, edgecolor="white", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
        ax.set_ylabel("2D Hypervolume (Recall × ILD, ↑ better)")
        ax.set_title(ref_label)
        ax.set_ylim(0, max(vals) * 1.24)
        for b, v in zip(bars, vals):
            pct = 100.0 * v / mmr_v
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + max(vals) * 0.025,
                f"{v:.5f}\n({pct:.1f}% MMR)",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "03_pareto_frontier_and_hypervolume.png")
    plt.close(fig)


def _plot_serving_latency(report: Dict, plot_dir: Path):
    lat = report["serving_latency"]
    dev_name = report["device_name"]
    batch_sizes = lat["batch_sizes"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    fig.suptitle(
        f"Serving Latency: Per-User (batch=1) & Per-Batch Sweep ({dev_name}, 29,858u × 40,981i)",
        fontsize=13.0, fontweight="bold", y=0.99,
    )

    # Top row: Per-user batch_size = 1 percentiles (GPU & CPU)
    stat_keys = ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]
    stat_labels = ["Mean", "p50", "p95", "p99"]
    for col_idx, (dev_key, title_dev) in enumerate([("gpu", f"GPU ({dev_name})"), ("cpu", "CPU")]):
        ax = axes[0, col_idx]
        pu = lat[dev_key]["per_user_batch1"]
        pe_v = [pu["pephn"][k] for k in stat_keys]
        m100_v = [pu["mmr_c100"][k] for k in stat_keys]
        m500_v = [pu["mmr_c500"][k] for k in stat_keys]

        x = np.arange(len(stat_keys))
        w = 0.25
        b1 = ax.bar(x - w, pe_v, width=w, color="#2563EB", label="PE-PHN (Retrieval)")
        b2 = ax.bar(x, m100_v, width=w, color="#F97316", label="MMR (C=100)")
        b3 = ax.bar(x + w, m500_v, width=w, color="#DC2626", label="MMR (C=500)")

        sp100 = pu["mmr_c100"]["mean_ms"] / max(pu["pephn"]["mean_ms"], 1e-9)
        sp500 = pu["mmr_c500"]["mean_ms"] / max(pu["pephn"]["mean_ms"], 1e-9)
        ax.set_xticks(x)
        ax.set_xticklabels(stat_labels, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Latency (ms / user, ↓ faster)")
        ax.set_title(f"Per-User Online (batch=1) — {title_dev}\nMean Speedup: {sp100:.2f}× vs C=100 | {sp500:.2f}× vs C=500")
        ax.set_ylim(0, max(m500_v) * 1.28)
        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + max(m500_v) * 0.015,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.1)

    # Bottom row: Per-batch amortized ms/user sweep (GPU & CPU, log y-axis)
    for col_idx, (dev_key, title_dev, adapt_ms) in enumerate([
        ("gpu", f"GPU ({dev_name})", lat["pephn_adapt_gpu_ms"]),
        ("cpu", "CPU", lat["pephn_adapt_cpu_ms"]),
    ]):
        ax = axes[1, col_idx]
        sw = lat[dev_key]["batch_sweep"]
        xs = np.arange(len(batch_sizes))
        pe_s = [sw[str(b)]["pephn_ms_per_user"] for b in batch_sizes]
        m100_s = [sw[str(b)]["mmr_c100_ms_per_user"] for b in batch_sizes]
        m500_s = [sw[str(b)]["mmr_c500_ms_per_user"] for b in batch_sizes]

        ax.plot(xs, pe_s, "-o", color="#2563EB", lw=2.4, ms=6.5, label="PE-PHN (Retrieval)")
        ax.plot(xs, m100_s, "-s", color="#F97316", lw=2.2, ms=6.0, label="MMR (C=100)")
        ax.plot(xs, m500_s, "-^", color="#DC2626", lw=2.2, ms=6.2, label="MMR (C=500)")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(b) for b in batch_sizes], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("User Batch Size")
        ax.set_ylabel("Amortized Latency (ms / user, log scale, ↓)")
        ax.set_title(f"Per-Batch Sweep — {title_dev}\n[1-time ray adaptation: {adapt_ms:.2f} ms]")
        for i in range(len(batch_sizes)):
            ax.text(xs[i], pe_s[i] * 0.72, f"{pe_s[i]:.3f}" if pe_s[i] < 1 else f"{pe_s[i]:.2f}",
                    ha="center", va="top", fontsize=7.0, color="#1D4ED8", fontweight="bold")
            ax.text(xs[i], m500_s[i] * 1.18, f"{m500_s[i]:.3f}" if m500_s[i] < 1 else f"{m500_s[i]:.2f}",
                    ha="center", va="bottom", fontsize=7.0, color="#991B1B", fontweight="bold")
        ax.set_ylim(min(pe_s) * 0.42, max(m500_s) * 2.2)
        ax.legend(loc="best", frameon=True, facecolor="white", fontsize=8.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "04_serving_latency_per_user_and_batch.png")
    plt.close(fig)


def generate_exp01_plots(report: Dict, plot_dir: Path):
    """Generate all 4 Experiment #1 plots (300 DPI) into plot_dir."""
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()
    _plot_sigmoid_audit(report, plot_dir)
    _plot_metrics_and_diagnostics(report, plot_dir)
    _plot_pareto_and_hypervolume(report, plot_dir)
    _plot_serving_latency(report, plot_dir)
