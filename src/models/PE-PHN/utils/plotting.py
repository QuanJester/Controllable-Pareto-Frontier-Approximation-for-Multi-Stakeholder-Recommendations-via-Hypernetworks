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


def generate_exp02_plot(report: Dict, plot_dir: Path):
    """Generate 2x2 comparison figure for Hybrid PE-PHN(0.5)+MMR vs. MMR at C=100 and C=500."""
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    base = report["base_lightgcn_raw"]
    pe_rays = report["pephn_rays"]
    mmr100 = report["mmr_c100"]
    mmr500 = report["mmr_c500"]
    hyb100 = report["hybrid_c100"]
    hyb500 = report["hybrid_c500"]
    hv = report["hypervolume"]

    lams = sorted(mmr100.keys(), key=lambda x: -float(x))
    pe_ild = [r["ild"] for r in pe_rays]
    pe_rec = [r["recall"] for r in pe_rays]
    pe_ndcg = [r["ndcg"] for r in pe_rays]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    fig.suptitle(
        "Hybrid PE-PHN(0.5) + MMR vs. LightGCN + MMR at Candidate Pool C=100 & C=500 (Gowalla, Raw Scores)",
        fontsize=13.0, fontweight="bold", y=0.99,
    )

    for ax_idx, (y_pe, mkey, y_base, ylabel, title) in enumerate([
        (pe_rec, "recall", base["recall"], "Recall@20 (↑ better)", "Recall@20 vs. ILD@20"),
        (pe_ndcg, "ndcg", base["ndcg"], "NDCG@20 (↑ better)", "NDCG@20 vs. ILD@20"),
    ]):
        ax = axes[0, ax_idx]
        ax.plot([mmr100[l]["ild"] for l in lams], [mmr100[l][mkey] for l in lams],
                "-s", color="#F97316", lw=2.0, ms=5.5, label="LightGCN + MMR (C=100)")
        ax.plot([mmr500[l]["ild"] for l in lams], [mmr500[l][mkey] for l in lams],
                "-D", color="#DC2626", lw=2.2, ms=5.5, label="LightGCN + MMR (C=500)")
        ax.plot([hyb100[l]["ild"] for l in lams], [hyb100[l][mkey] for l in lams],
                "--^", color="#8B5CF6", lw=2.0, ms=5.8, label="Hybrid PE-PHN(0.5) + MMR (C=100)")
        ax.plot([hyb500[l]["ild"] for l in lams], [hyb500[l][mkey] for l in lams],
                "-^", color="#5B21B6", lw=2.4, ms=6.2, label="Hybrid PE-PHN(0.5) + MMR (C=500)")
        ax.plot(pe_ild, y_pe, "-o", color="#2563EB", lw=2.2, ms=5.6, label="PE-PHN (Retrieval-Only)")
        ax.scatter([base["ild"]], [y_base], marker="*", s=240, color="#F59E0B", edgecolor="#78350F",
                   zorder=6, label=f"Base LightGCN ({y_base:.4f}, {base['ild']:.4f})")
        ax.set_xlabel("ILD@20 on Frozen E_base (↑ more diverse)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    methods = [
        ("pephn", "PE-PHN\n(Only)", "#2563EB"),
        ("mmr_c100", "MMR\n(C=100)", "#F97316"),
        ("mmr_c500", "MMR\n(C=500)", "#DC2626"),
        ("hybrid_c100", "Hybrid\n(C=100)", "#8B5CF6"),
        ("hybrid_c500", "Hybrid\n(C=500)", "#5B21B6"),
    ]
    for col_idx, (hv_key, ref_label) in enumerate([
        ("ref1_hv", f"2D Hypervolume — Ref 1 = {hv['ref1']}"),
        ("ref2_hv", f"2D Hypervolume — Ref 2 = {hv['ref2']}"),
    ]):
        ax = axes[1, col_idx]
        vals = [hv[hv_key][mk] for mk, _, _ in methods]
        ref_v = max(hv[hv_key]["mmr_c500"], 1e-12)
        cols = [c for _, _, c in methods]
        labels = [lb for _, lb, _ in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, vals, color=cols, width=0.60, edgecolor="white", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
        ax.set_ylabel("2D Hypervolume (Recall × ILD, ↑ better)")
        ax.set_title(f"{ref_label}\n[% compared to MMR (C=500)]")
        ax.set_ylim(0, max(vals) * 1.25)
        for b, v in zip(bars, vals):
            pct = 100.0 * v / ref_v
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + max(vals) * 0.025,
                f"{v:.5f}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "05_hybrid_vs_mmr_c500.png")
    plt.close(fig)


def _simplex_to_xy(rays):
    """Map barycentric (p_acc, p_div, p_fair) to equilateral triangle 2D coordinates."""
    # Corners: Accuracy (0, 0), Diversity (1, 0), Fairness (0.5, sqrt(3)/2)
    h = np.sqrt(3.0) / 2.0
    xs = [r[1] + 0.5 * r[2] for r in rays]
    ys = [h * r[2] for r in rays]
    return np.asarray(xs), np.asarray(ys)


def generate_exp03_plots(report: Dict, plot_dir: Path):
    """Generate all 3 publication-grade 300-DPI plots for Experiment 03 (3-Task Fairness)."""
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    _setup_style()

    base = report["base_lightgcn_raw"]
    pe = report["pephn_3task_summary"]
    interp = report["corner_interp_summary"]
    pe_epo = report.get("pephn_3task_epo_summary")
    interp_epo = report.get("corner_interp_epo_summary")
    epo_hists = report.get("epo_training_histories")
    mmr100 = report["mmr_c100"]
    mmr500 = report["mmr_c500"]
    fmmr100 = report.get("fair_mmr_c100")
    fmmr500 = report.get("fair_mmr_c500")
    hyb100 = report["hybrid_c100"]
    hyb500 = report["hybrid_c500"]
    hv = report["hypervolume_3d"]
    hists = report["training_histories"]
    lat = report["serving_latency_gpu"]
    dev_name = report["device_name"]

    # ------------------------------------------------------------------
    # Plot 06: 3 Ternary Simplex Heatmaps + Softmax Concentration Check
    # ------------------------------------------------------------------
    rays = [r["ray"] for r in pe]
    sx, sy = _simplex_to_xy(rays)
    h = np.sqrt(3.0) / 2.0
    tri_x = [0.0, 1.0, 0.5, 0.0]
    tri_y = [0.0, 0.0, h, 0.0]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.6))
    fig.suptitle(
        "EXP03: 3-Task PE-PHN Simplex Trade-offs (Accuracy × Diversity × 80/20 Fairness, 3 Seeds)",
        fontsize=13.2, fontweight="bold", y=0.99,
    )

    simplex_specs = [
        (axes[0, 0], "recall_mean", "viridis", "Recall@20 (↑ Accuracy)"),
        (axes[0, 1], "ild_mean", "plasma", "ILD@20 on Frozen E_base (↑ Diversity)"),
        (axes[1, 0], "tail_share_mean", "cividis", "Tail-Share@20 (↑ 80% Producer Fairness)"),
    ]
    for ax, key, cmap, title in simplex_specs:
        vals = np.array([r[key] for r in pe])
        ax.plot(tri_x, tri_y, color="#334155", lw=1.8, zorder=1)
        ax.tricontourf(sx, sy, vals, levels=16, cmap=cmap, alpha=0.82, zorder=0)
        sc = ax.scatter(sx, sy, c=vals, cmap=cmap, s=110, edgecolor="white", linewidth=1.1, zorder=3)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
        cbar.ax.tick_params(labelsize=8.2)

        for xi, yi, vi, rvec in zip(sx, sy, vals, rays):
            # Annotate all 15 points cleanly; bold corners
            is_corner = max(rvec) == 1.0
            ax.text(
                xi, yi + (0.032 if yi < 0.7 else -0.055),
                f"{vi:.3f}",
                ha="center", va="center",
                fontsize=7.3 if is_corner else 6.5,
                fontweight="bold" if is_corner else "normal",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=4,
            )

        ax.text(-0.02, -0.065, "Accuracy\n(1, 0, 0)", ha="center", va="top", fontsize=8.4, fontweight="bold")
        ax.text(1.02, -0.065, "Diversity\n(0, 1, 0)", ha="center", va="top", fontsize=8.4, fontweight="bold")
        ax.text(0.50, h + 0.045, "Fairness 80/20\n(0, 0, 1)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xlim(-0.14, 1.14)
        ax.set_ylim(-0.16, h + 0.14)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, pad=8)

    # Panel (1, 1): Softmax concentration check across 25 epochs (3 seeds)
    ax = axes[1, 1]
    eps = hists[0]["epoch"]
    ysq_m = np.mean([hi["sum_y_sq"] for hi in hists], axis=0)
    ysq_sd = np.std([hi["sum_y_sq"] for hi in hists], axis=0)
    ax.plot(eps, ysq_m, "-D", color="#DC2626", lw=2.2, ms=4.2, label=r"Mean $\sum_i \hat{y}_{ui}^2$ (3 seeds)")
    ax.fill_between(eps, ysq_m - ysq_sd, ysq_m + ysq_sd, color="#DC2626", alpha=0.16)
    ax.axhline(1.0, color="#111827", ls="--", lw=1.5, label="Collapse Shortcut (1.0)")
    ax.axhline(1.0 / 50.0, color="#059669", ls=":", lw=1.5, label="Uniform C=50 (0.02)")
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\sum_i \hat{y}_{ui}^2$")
    ax.set_title(r"Softmax Concentration Check ($\ll 1$ = No Shortcut)")
    ax.legend(loc="center right", frameon=True, facecolor="white", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "06_exp03_simplex_heatmaps.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 07: 3D Pareto Space + Accuracy-Fairness + 3D Hypervolume (C=100 & C=500)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16.0, 10.6))
    fig.suptitle(
        "EXP03: 3-Objective Pareto Space & Exact 3D Hypervolume (Recall × ILD × Tail-Share, Gowalla)",
        fontsize=13.4, fontweight="bold", y=0.99,
    )

    lams = sorted(mmr100.keys(), key=lambda x: -float(x))

    # (0, 0): 3D scatter
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax3d.scatter(
        [r["ild_mean"] for r in pe], [r["tail_share_mean"] for r in pe], [r["recall_mean"] for r in pe],
        c="#2563EB", s=48, label="PE-PHN LS (15 rays)", depthshade=True,
    )
    if pe_epo:
        ax3d.scatter(
            [r["ild_mean"] for r in pe_epo], [r["tail_share_mean"] for r in pe_epo], [r["recall_mean"] for r in pe_epo],
            c="#DB2777", marker="H", s=54, label="PE-PHN EPO (15 rays)", depthshade=True,
        )
    ax3d.plot(
        [mmr100[l]["ild"] for l in lams], [mmr100[l]["tail_share"] for l in lams], [mmr100[l]["recall"] for l in lams],
        "-s", color="#F97316", lw=1.7, ms=4.2, label="MMR (C=100)",
    )
    ax3d.plot(
        [mmr500[l]["ild"] for l in lams], [mmr500[l]["tail_share"] for l in lams], [mmr500[l]["recall"] for l in lams],
        "-D", color="#DC2626", lw=1.7, ms=4.2, label="MMR (C=500)",
    )
    if fmmr100:
        ax3d.scatter(
            [m["ild"] for m in fmmr100], [m["tail_share"] for m in fmmr100], [m["recall"] for m in fmmr100],
            c="#0D9488", marker="P", s=44, alpha=0.88, label="Fair-MMR (C=100, 15 rays)",
        )
    if fmmr500:
        ax3d.scatter(
            [m["ild"] for m in fmmr500], [m["tail_share"] for m in fmmr500], [m["recall"] for m in fmmr500],
            c="#0F766E", marker="X", s=48, alpha=0.95, label="Fair-MMR (C=500, 15 rays)",
        )
    ax3d.scatter(
        [p["ild"] for p in hyb100], [p["tail_share"] for p in hyb100], [p["recall"] for p in hyb100],
        c="#8B5CF6", marker="^", s=34, alpha=0.85, label="Hybrid 3D (C=100)",
    )
    ax3d.scatter(
        [p["ild"] for p in hyb500], [p["tail_share"] for p in hyb500], [p["recall"] for p in hyb500],
        c="#5B21B6", marker="^", s=44, alpha=0.95, label="Hybrid 3D (C=500)",
    )
    ax3d.scatter([base["ild"]], [base["tail_share"]], [base["recall"]],
                 c="#F59E0B", edgecolor="#78350F", marker="*", s=180, label="Base LightGCN")
    ax3d.set_xlabel("ILD@20", labelpad=5, fontsize=8.8)
    ax3d.set_ylabel("Tail-Share@20", labelpad=5, fontsize=8.8)
    ax3d.set_zlabel("Recall@20", labelpad=5, fontsize=8.8)
    ax3d.view_init(elev=22, azim=132)
    ax3d.set_title("3D Objective Space", pad=4)
    ax3d.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", ncol=1)

    # (0, 1): 2D projection Recall@20 vs Tail-Share@20
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.scatter([r["tail_share_mean"] for r in pe], [r["recall_mean"] for r in pe],
                c="#2563EB", s=58, zorder=4, label="PE-PHN LS (15 rays)")
    if pe_epo:
        ax2.scatter([r["tail_share_mean"] for r in pe_epo], [r["recall_mean"] for r in pe_epo],
                    c="#DB2777", marker="H", s=62, zorder=5, label="PE-PHN EPO (15 rays)")
    ax2.plot([mmr100[l]["tail_share"] for l in lams], [mmr100[l]["recall"] for l in lams],
             "-s", color="#F97316", lw=1.9, ms=4.8, label="MMR (C=100)")
    ax2.plot([mmr500[l]["tail_share"] for l in lams], [mmr500[l]["recall"] for l in lams],
             "-D", color="#DC2626", lw=2.0, ms=4.8, label="MMR (C=500)")
    if fmmr100:
        ax2.scatter([m["tail_share"] for m in fmmr100], [m["recall"] for m in fmmr100],
                    c="#0D9488", marker="P", s=52, alpha=0.88, zorder=4, label="Fair-MMR (C=100, 15 rays)")
    if fmmr500:
        ax2.scatter([m["tail_share"] for m in fmmr500], [m["recall"] for m in fmmr500],
                    c="#0F766E", marker="X", s=56, alpha=0.95, zorder=5, label="Fair-MMR (C=500, 15 rays)")
    ax2.scatter([p["tail_share"] for p in hyb100], [p["recall"] for p in hyb100],
                c="#8B5CF6", marker="^", s=40, alpha=0.85, label="Hybrid 3D (C=100)")
    ax2.scatter([p["tail_share"] for p in hyb500], [p["recall"] for p in hyb500],
                c="#5B21B6", marker="^", s=46, alpha=0.92, label="Hybrid 3D (C=500)")
    ax2.scatter([base["tail_share"]], [base["recall"]], c="#F59E0B", edgecolor="#78350F",
                marker="*", s=240, zorder=6, label=f"Base ({base['recall']:.3f}, {base['tail_share']:.2f})")
    ax2.set_xlabel("Tail-Share@20 — 80% Producer Group (↑ fairer)")
    ax2.set_ylabel("Recall@20 (↑ more accurate)")
    ax2.set_title("Accuracy vs. 80/20 Producer Fairness")
    ax2.legend(loc="best", fontsize=7.4, frameon=True, facecolor="white", ncol=2)

    # Bottom row: Exact 3D Hypervolume bar charts (Ref 1 & Ref 2)
    methods = [
        ("pephn_3task", "PE-PHN\n(LS)", "#2563EB"),
        ("corner_interp", "3-Corner\n(LS)", "#059669"),
    ]
    if "pephn_3task_epo" in hv["ref1_hv"]:
        methods.append(("pephn_3task_epo", "PE-PHN\n(EPO)", "#DB2777"))
    if "corner_interp_epo" in hv["ref1_hv"]:
        methods.append(("corner_interp_epo", "3-Corner\n(EPO)", "#9D174D"))
    methods.extend([
        ("mmr_c100", "MMR\n(C=100)", "#F97316"),
        ("mmr_c500", "MMR\n(C=500)", "#DC2626"),
    ])
    if "fair_mmr_c100" in hv["ref1_hv"]:
        methods.append(("fair_mmr_c100", "Fair-MMR\n(C=100)", "#0D9488"))
    if "fair_mmr_c500" in hv["ref1_hv"]:
        methods.append(("fair_mmr_c500", "Fair-MMR\n(C=500)", "#0F766E"))
    methods.extend([
        ("hybrid_c100", "Hybrid\n(C=100)", "#8B5CF6"),
        ("hybrid_c500", "Hybrid\n(C=500)", "#5B21B6"),
    ])
    ref_baseline_key = "fair_mmr_c500" if "fair_mmr_c500" in hv["ref1_hv"] else "mmr_c500"
    ref_baseline_label = "Fair-MMR (C=500)" if ref_baseline_key == "fair_mmr_c500" else "MMR (C=500)"

    for col_idx, (hv_key, ref_label) in enumerate([
        ("ref1_hv", f"Exact 3D HV — Ref 1 = {hv['ref1']}"),
        ("ref2_hv", f"Exact 3D HV — Ref 2 = {hv['ref2']}"),
    ]):
        axb = fig.add_subplot(2, 2, 3 + col_idx)
        vals = [hv[hv_key][mk] for mk, _, _ in methods]
        ref_v = max(hv[hv_key][ref_baseline_key], 1e-12)
        x = np.arange(len(methods))
        bars = axb.bar(x, vals, color=[c for _, _, c in methods], width=0.68, edgecolor="white")
        axb.set_xticks(x)
        axb.set_xticklabels([lb for _, lb, _ in methods], fontsize=6.6 if len(methods) > 8 else 7.6, fontweight="bold")
        axb.set_ylabel("3D HV (Rec × ILD × Tail-Share, ↑)")
        axb.set_title(f"{ref_label}\n[% compared to {ref_baseline_label}]")
        axb.set_ylim(0, max(vals) * 1.28)
        for b, v in zip(bars, vals):
            pct = 100.0 * v / ref_v
            axb.text(
                b.get_x() + b.get_width() / 2,
                v + max(vals) * 0.025,
                f"{v:.4f}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=6.1 if len(methods) > 8 else 6.9, fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "07_exp03_3d_pareto_and_hypervolume.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 08: GPU-Only Serving Latency (PE-PHN vs Hybrid vs MMR vs Fair-MMR)
    # ------------------------------------------------------------------
    pu = lat["per_user_batch1"]
    sw = lat["batch_sweep"]
    batch_sizes = lat["batch_sizes"]
    adapt_ms = lat["pephn_adapt_gpu_ms"]
    has_fair_lat = "fair_mmr_c100" in pu and "fair_mmr_c500" in pu

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6))
    fig.suptitle(
        f"EXP03: GPU-Only Serving Latency — PE-PHN vs. Hybrid vs. MMR vs. Fair-MMR ({dev_name}, 29,858u × 40,981i)",
        fontsize=12.6, fontweight="bold", y=0.99,
    )

    # (0, 0): batch=1 percentiles (Mean, p50, p95, p99)
    ax = axes[0, 0]
    stat_keys = ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]
    stat_labels = ["Mean", "p50", "p95", "p99"]
    series = [
        ("pephn_fixed", "PE-PHN (fixed)", "#2563EB"),
        ("pephn_dynamic", "PE-PHN (dyn)", "#0284C7"),
        ("mmr_c100", "MMR (C=100)", "#F97316"),
        ("hybrid_c100", "Hybrid (C=100)", "#8B5CF6"),
        ("mmr_c500", "MMR (C=500)", "#DC2626"),
        ("hybrid_c500", "Hybrid (C=500)", "#5B21B6"),
    ]
    if has_fair_lat:
        series.insert(3, ("fair_mmr_c100", "Fair-MMR (C=100)", "#0D9488"))
        series.insert(6, ("fair_mmr_c500", "Fair-MMR (C=500)", "#0F766E"))
    x = np.arange(len(stat_keys))
    w = 0.102 if len(series) == 8 else 0.135
    for idx_s, (sk, sname, scol) in enumerate(series):
        offset = (idx_s - (len(series) - 1) / 2.0) * w
        vals = [pu[sk][k] for k in stat_keys]
        bars = ax.bar(x + offset, vals, width=w, color=scol, label=sname)
        if sk in ("pephn_fixed", "fair_mmr_c500", "mmr_c500"):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stat_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Latency (ms / user, ↓ faster)")
    ax.set_title(f"Per-User Online (batch=1, GPU)\n[1-time ray adaptation: {adapt_ms:.2f} ms]")
    ax.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, facecolor="white")

    # (0, 1): Speedup at batch=1 vs Fair-MMR (or MMR if unavailable)
    ax = axes[0, 1]
    if has_fair_lat:
        sp_labels = [
            "PE-PHN (fixed)\nvs Fair-MMR C=100",
            "PE-PHN (fixed)\nvs Fair-MMR C=500",
            "PE-PHN (dyn)\nvs Fair-MMR C=100",
            "PE-PHN (dyn)\nvs Fair-MMR C=500",
        ]
        sp_vals = [
            pu["fair_mmr_c100"]["mean_ms"] / max(pu["pephn_fixed"]["mean_ms"], 1e-9),
            pu["fair_mmr_c500"]["mean_ms"] / max(pu["pephn_fixed"]["mean_ms"], 1e-9),
            pu["fair_mmr_c100"]["mean_ms"] / max(pu["pephn_dynamic"]["mean_ms"], 1e-9),
            pu["fair_mmr_c500"]["mean_ms"] / max(pu["pephn_dynamic"]["mean_ms"], 1e-9),
        ]
        sp_title = "Per-User (batch=1) Speedup vs. Fair-MMR (GPU)"
    else:
        sp_labels = [
            "PE-PHN (fixed)\nvs MMR C=100",
            "PE-PHN (fixed)\nvs MMR C=500",
            "PE-PHN (dyn)\nvs MMR C=100",
            "PE-PHN (dyn)\nvs MMR C=500",
        ]
        sp_vals = [
            pu["mmr_c100"]["mean_ms"] / max(pu["pephn_fixed"]["mean_ms"], 1e-9),
            pu["mmr_c500"]["mean_ms"] / max(pu["pephn_fixed"]["mean_ms"], 1e-9),
            pu["mmr_c100"]["mean_ms"] / max(pu["pephn_dynamic"]["mean_ms"], 1e-9),
            pu["mmr_c500"]["mean_ms"] / max(pu["pephn_dynamic"]["mean_ms"], 1e-9),
        ]
        sp_title = "Per-User (batch=1) Speedup vs. MMR (GPU)"
    xs = np.arange(len(sp_labels))
    bars = ax.bar(xs, sp_vals, color=["#2563EB", "#1D4ED8", "#0284C7", "#0369A1"], width=0.56, edgecolor="white")
    ax.axhline(1.0, color="#111827", ls="--", lw=1.2, label="1.0× (Parity)")
    ax.set_xticks(xs)
    ax.set_xticklabels(sp_labels, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Speedup Ratio (× faster, ↑ better)")
    ax.set_title(sp_title)
    ax.set_ylim(0, max(sp_vals) * 1.24)
    for b, v in zip(bars, sp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(sp_vals) * 0.025, f"{v:.2f}×", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2)

    # Bottom row: Per-batch GPU latency sweeps for C=100 and C=500
    for col_idx, ck in enumerate([100, 500]):
        ax = axes[1, col_idx]
        bx = np.arange(len(batch_sizes))
        pe_f = [sw[str(b)]["pephn_fixed_ms"] for b in batch_sizes]
        pe_d = [sw[str(b)]["pephn_dynamic_ms"] for b in batch_sizes]
        mmr_v = [sw[str(b)][f"mmr_c{ck}_ms"] for b in batch_sizes]
        hyb_v = [sw[str(b)][f"hybrid_c{ck}_ms"] for b in batch_sizes]

        ax.plot(bx, pe_f, "-o", color="#2563EB", lw=2.3, ms=6.0, label="PE-PHN (fixed-ray)")
        ax.plot(bx, pe_d, "--o", color="#0284C7", lw=1.9, ms=4.8, label="PE-PHN (dynamic-ray)")
        ax.plot(bx, mmr_v, "-s", color="#DC2626" if ck == 500 else "#F97316", lw=2.0, ms=5.5, label=f"MMR (C={ck})")
        all_tops = [mmr_v, hyb_v]
        if f"fair_mmr_c{ck}_ms" in sw[str(batch_sizes[0])]:
            fmmr_v = [sw[str(b)][f"fair_mmr_c{ck}_ms"] for b in batch_sizes]
            ax.plot(bx, fmmr_v, "-P", color="#0F766E" if ck == 500 else "#0D9488", lw=2.0, ms=6.0, label=f"Fair-MMR (C={ck})")
            all_tops.append(fmmr_v)
        ax.plot(bx, hyb_v, "-^", color="#5B21B6" if ck == 500 else "#8B5CF6", lw=2.0, ms=5.6, label=f"Hybrid (C={ck})")
        ax.set_yscale("log")
        ax.set_xticks(bx)
        ax.set_xticklabels([str(b) for b in batch_sizes], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("User Batch Size")
        ax.set_ylabel("Amortized Latency (ms / user, log scale, ↓)")
        ax.set_title(f"Per-Batch GPU Sweep — Candidate Pool C={ck}")
        for i in range(len(batch_sizes)):
            ax.text(bx[i], pe_f[i] * 0.72, f"{pe_f[i]:.3f}" if pe_f[i] < 1 else f"{pe_f[i]:.2f}",
                    ha="center", va="top", fontsize=7.0, color="#1D4ED8", fontweight="bold")
            top_v = max(arr[i] for arr in all_tops)
            ax.text(bx[i], top_v * 1.18, f"{top_v:.3f}" if top_v < 1 else f"{top_v:.2f}",
                    ha="center", va="bottom", fontsize=7.0, color="#7F1D1D", fontweight="bold")
        ax.set_ylim(min(pe_f) * 0.42, max(max(arr) for arr in all_tops) * 2.2)
        ax.legend(loc="best", fontsize=7.8, frameon=True, facecolor="white")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_dir / "08_exp03_gpu_serving_latency.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 09: Practical Recall-Constrained 3D Hypervolume Analysis
    # ------------------------------------------------------------------
    if "practical_recall_sweep" in hv:
        ps = hv["practical_recall_sweep"]
        floors = ps["recall_floors"]
        ild_fl = ps["ild_floor"]
        tail_fl = ps["tail_floor"]
        by_tau = ps["by_tau"]
        base_rec = base["recall"]

        method_specs = [
            ("pephn_3task", "PE-PHN (LS)", "#2563EB", "-o", 2.3),
            ("corner_interp", "3-Corner (LS)", "#059669", "--s", 1.8),
            ("pephn_3task_epo", "PE-PHN (EPO)", "#DB2777", "-H", 2.3),
            ("corner_interp_epo", "3-Corner (EPO)", "#9D174D", "--D", 1.8),
            ("mmr_c100", "MMR (C=100)", "#F97316", "-s", 1.7),
            ("mmr_c500", "MMR (C=500)", "#DC2626", "-D", 1.8),
            ("fair_mmr_c100", "Fair-MMR (C=100)", "#0D9488", "-P", 2.3),
            ("fair_mmr_c500", "Fair-MMR (C=500)", "#0F766E", "-X", 2.2),
            ("hybrid_c100", "Hybrid (C=100)", "#8B5CF6", "-^", 1.8),
            ("hybrid_c500", "Hybrid (C=500)", "#5B21B6", "-v", 1.9),
        ]
        # Keep only methods present in the sweep
        first_tau = f"{floors[0]:.2f}"
        method_specs = [m for m in method_specs if m[0] in by_tau[first_tau]["hv"]]

        fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4))
        fig.suptitle(
            f"EXP03: Practical Recall-Constrained 3D Hypervolume (ILD ≥ {ild_fl:.2f}, Tail ≥ {tail_fl:.2f}, Gowalla)",
            fontsize=13.2, fontweight="bold", y=0.99,
        )

        # Panel (0, 0): Exact 3D HV vs Recall Floor (log scale, mask <= 0 safely)
        ax = axes[0, 0]
        for mk, mlabel, mcol, mstyle, mlw in method_specs:
            xs_p, ys_p = [], []
            for tau in floors:
                val = by_tau[f"{tau:.2f}"]["hv"][mk]
                if val > 0.0:
                    xs_p.append(tau)
                    ys_p.append(val)
            if xs_p:
                ax.plot(xs_p, ys_p, mstyle, color=mcol, lw=mlw, ms=5.8, label=mlabel)
        ax.axvline(0.12, color="#475569", ls="--", lw=1.2, alpha=0.8)
        ax.axvline(0.15, color="#991B1B", ls=":", lw=1.4, alpha=0.85)
        ax.text(0.1205, 0.011, "τ=0.12\n(66% Base)", fontsize=7.0, color="#334155", va="top")
        ax.text(0.1505, 0.011, "τ=0.15\n(82.5% Base)", fontsize=7.0, color="#991B1B", va="top")
        ax.set_yscale("log")
        ax.set_xticks(floors)
        ax.set_xticklabels([f"{t:.2f}" for t in floors], fontsize=9.0, fontweight="bold")
        ax.set_xlabel(r"Minimum Recall@20 Floor ($\tau_{\mathrm{rec}}$)")
        ax.set_ylabel("Exact 3D HV (log scale, ↑ better)")
        ax.set_title("3D Hypervolume vs. Recall Floor")
        ax.legend(loc="lower left", ncol=2, fontsize=7.3, frameon=True, facecolor="white")

        # Panel (0, 1): Feasible Operating Density (% of swept rays meeting floor)
        ax = axes[0, 1]
        for mk, mlabel, mcol, mstyle, mlw in method_specs:
            pcts = [
                100.0 * by_tau[f"{tau:.2f}"]["valid_counts"][mk] / max(by_tau[f"{tau:.2f}"]["total_counts"][mk], 1)
                for tau in floors
            ]
            ax.plot(floors, pcts, mstyle, color=mcol, lw=mlw, ms=5.6, label=mlabel)
        ax.axvline(0.12, color="#475569", ls="--", lw=1.2, alpha=0.8)
        ax.axvline(0.15, color="#991B1B", ls=":", lw=1.4, alpha=0.85)
        ax.set_xticks(floors)
        ax.set_xticklabels([f"{t:.2f}" for t in floors], fontsize=9.0, fontweight="bold")
        ax.set_ylim(-3, 108)
        ax.set_xlabel(r"Minimum Recall@20 Floor ($\tau_{\mathrm{rec}}$)")
        ax.set_ylabel("Feasible Operating Points (% of rays, ↑)")
        ax.set_title(f"Feasible Density (Recall ≥ τ, ILD ≥ {ild_fl:.2f}, Tail ≥ {tail_fl:.2f})")
        ax.legend(loc="lower left", ncol=2, fontsize=7.3, frameon=True, facecolor="white")

        # Bottom panels: Bar charts at tau = 0.12 and tau = 0.15
        bar_short = {
            "pephn_3task": "PE-PHN\n(LS)",
            "corner_interp": "3-Corner\n(LS)",
            "pephn_3task_epo": "PE-PHN\n(EPO)",
            "corner_interp_epo": "3-Corner\n(EPO)",
            "mmr_c100": "MMR\n(C=100)",
            "mmr_c500": "MMR\n(C=500)",
            "fair_mmr_c100": "Fair-MMR\n(C=100)",
            "fair_mmr_c500": "Fair-MMR\n(C=500)",
            "hybrid_c100": "Hybrid\n(C=100)",
            "hybrid_c500": "Hybrid\n(C=500)",
        }
        bar_specs = [
            (
                axes[1, 0], "0.12", "fair_mmr_c100", "Fair-MMR C=100",
                f"Practical Region — Ref = (0.12, {ild_fl:.2f}, {tail_fl:.2f}) [≥{100.0*0.12/base_rec:.0f}% Base Recall]",
            ),
            (
                axes[1, 1], "0.15", "fair_mmr_c500", "Fair-MMR C=500",
                f"High-Accuracy Region — Ref = (0.15, {ild_fl:.2f}, {tail_fl:.2f}) [≥{100.0*0.15/base_rec:.1f}% Base Recall]",
            ),
        ]
        for axb, tau_k, ref_mk, ref_name, btitle in bar_specs:
            entry = by_tau[tau_k]
            vals = [entry["hv"][mk] for mk, *_ in method_specs]
            ref_v = max(entry["hv"][ref_mk], 1e-12)
            x = np.arange(len(method_specs))
            bars = axb.bar(x, vals, color=[m[2] for m in method_specs], width=0.68, edgecolor="white")
            axb.set_xticks(x)
            axb.set_xticklabels([bar_short[m[0]] for m in method_specs], fontsize=6.5 if len(method_specs) > 8 else 7.6, fontweight="bold")
            axb.set_ylabel("3D HV (Rec × ILD × Tail-Share, ↑)")
            axb.set_title(f"{btitle}\n[% vs {ref_name} | valid/total rays]")
            axb.set_ylim(0, max(vals) * 1.32)
            for b, v, (mk, *_) in zip(bars, vals, method_specs):
                pct = 100.0 * v / ref_v
                vc = entry["valid_counts"][mk]
                tc = entry["total_counts"][mk]
                axb.text(
                    b.get_x() + b.get_width() / 2,
                    v + max(vals) * 0.025,
                    f"{v:.4f}\n({pct:.0f}%)\n[{vc}/{tc}]",
                    ha="center", va="bottom", fontsize=5.8 if len(method_specs) > 8 else 6.6, fontweight="bold",
                )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(plot_dir / "09_exp03_practical_recall_constrained_hv.png")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 10: Linear Scalarization (LS) vs Exact Pareto Optimal (EPO) Ablation
    # ------------------------------------------------------------------
    if pe_epo and interp_epo and epo_hists:
        fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.2))
        fig.suptitle(
            "EXP03 Ablation: 3-Task Linear Scalarization (Grad-Norm) vs. Exact Pareto Optimal (EPO) Solver",
            fontsize=13.2, fontweight="bold", y=0.99,
        )

        # (0, 0): Recall@20 vs Tail-Share@20
        ax = axes[0, 0]
        ax.scatter([r["tail_share_mean"] for r in pe], [r["recall_mean"] for r in pe],
                   c="#2563EB", marker="o", s=64, zorder=4, label="PE-PHN LS (15 rays)")
        ax.scatter([r["tail_share_mean"] for r in pe_epo], [r["recall_mean"] for r in pe_epo],
                   c="#DB2777", marker="H", s=74, zorder=5, label="PE-PHN EPO (15 rays)")
        if fmmr100:
            ax.scatter([m["tail_share"] for m in fmmr100], [m["recall"] for m in fmmr100],
                       c="#0D9488", marker="P", s=54, alpha=0.88, zorder=3, label="Fair-MMR (C=100)")
        ax.scatter([base["tail_share"]], [base["recall"]], c="#F59E0B", edgecolor="#78350F",
                   marker="*", s=240, zorder=6, label=f"Base ({base['recall']:.3f}, {base['tail_share']:.2f})")
        ax.set_xlabel("Tail-Share@20 — 80% Producer Group (↑ fairer)")
        ax.set_ylabel("Recall@20 (↑ more accurate)")
        ax.set_title("Accuracy vs. Producer Fairness (LS vs. EPO)")
        ax.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")

        # (0, 1): Recall@20 vs ILD@20
        ax = axes[0, 1]
        ax.scatter([r["ild_mean"] for r in pe], [r["recall_mean"] for r in pe],
                   c="#2563EB", marker="o", s=64, zorder=4, label="PE-PHN LS (15 rays)")
        ax.scatter([r["ild_mean"] for r in pe_epo], [r["recall_mean"] for r in pe_epo],
                   c="#DB2777", marker="H", s=74, zorder=5, label="PE-PHN EPO (15 rays)")
        if fmmr100:
            ax.scatter([m["ild"] for m in fmmr100], [m["recall"] for m in fmmr100],
                       c="#0D9488", marker="P", s=54, alpha=0.88, zorder=3, label="Fair-MMR (C=100)")
        ax.scatter([base["ild"]], [base["recall"]], c="#F59E0B", edgecolor="#78350F",
                   marker="*", s=240, zorder=6, label=f"Base ({base['recall']:.3f}, {base['ild']:.2f})")
        ax.set_xlabel("ILD@20 on Frozen E_base (↑ more diverse)")
        ax.set_ylabel("Recall@20 (↑ more accurate)")
        ax.set_title("Accuracy vs. Diversity (LS vs. EPO)")
        ax.legend(loc="best", fontsize=8.0, frameon=True, facecolor="white")

        # (1, 0): EPO training diagnostics (sum_y_sq LS vs EPO + bal%/fallback% on twin axis)
        ax = axes[1, 0]
        eps_ls = hists[0]["epoch"]
        ysq_ls_m = np.mean([hi["sum_y_sq"] for hi in hists], axis=0)
        eps_epo = epo_hists[0]["epoch"]
        ysq_epo_m = np.mean([hi["sum_y_sq"] for hi in epo_hists], axis=0)
        bal_m = np.mean([hi["bal_pct"] for hi in epo_hists], axis=0)
        fb_m = np.mean([hi["fallback_pct"] for hi in epo_hists], axis=0)

        l1, = ax.plot(eps_ls, ysq_ls_m, "-o", color="#2563EB", lw=2.0, ms=4.0, label=r"LS $\sum \hat{y}_{ui}^2$")
        l2, = ax.plot(eps_epo, ysq_epo_m, "-H", color="#DB2777", lw=2.0, ms=4.4, label=r"EPO $\sum \hat{y}_{ui}^2$")
        ax.axhline(1.0, color="#111827", ls="--", lw=1.2, alpha=0.7)
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"Softmax Concentration $\sum_i \hat{y}_{ui}^2$")
        ax.set_title("Training Diagnostics: Softmax Check & EPO LP Mode (%)")

        ax_r = ax.twinx()
        l3, = ax_r.plot(eps_epo, bal_m, "--^", color="#059669", lw=1.8, ms=4.0, label="EPO bal (%)")
        l4, = ax_r.plot(eps_epo, fb_m, ":s", color="#DC2626", lw=1.8, ms=4.0, label="EPO fallback (%)")
        ax_r.set_ylim(-3, 108)
        ax_r.set_ylabel("EPO LP Mode (% of batches)")
        ax.legend(handles=[l1, l2, l3, l4], loc="center right", fontsize=7.8, frameon=True, facecolor="white")

        # (1, 1): Grouped 3D HV across 4 operating regimes (% of Fair-MMR C=100)
        ax = axes[1, 1]
        regimes = [
            ("Ref 1\n(0, 0, 0)", hv["ref1_hv"]),
            ("Ref 2\n(0.05, 0.3, 0.1)", hv["ref2_hv"]),
        ]
        if "practical_recall_sweep" in hv:
            bt = hv["practical_recall_sweep"]["by_tau"]
            if "0.12" in bt:
                regimes.append(("τ=0.12\n(66% Base)", bt["0.12"]["hv"]))
            if "0.15" in bt:
                regimes.append(("τ=0.15\n(82.5% Base)", bt["0.15"]["hv"]))

        comp_methods = [
            ("pephn_3task", "PE-PHN (LS)", "#2563EB"),
            ("corner_interp", "3-Corner (LS)", "#059669"),
            ("pephn_3task_epo", "PE-PHN (EPO)", "#DB2777"),
            ("corner_interp_epo", "3-Corner (EPO)", "#9D174D"),
        ]
        x = np.arange(len(regimes))
        w = 0.19
        max_pct = 0.0
        for idx_m, (mk, mname, mcol) in enumerate(comp_methods):
            offset = (idx_m - (len(comp_methods) - 1) / 2.0) * w
            pcts = [
                100.0 * rdict.get(mk, 0.0) / max(rdict.get("fair_mmr_c100", 1e-12), 1e-12)
                for _, rdict in regimes
            ]
            max_pct = max(max_pct, max(pcts))
            bars = ax.bar(x + offset, pcts, width=w, color=mcol, edgecolor="white", label=mname)
            for b, p in zip(bars, pcts):
                ax.text(
                    b.get_x() + b.get_width() / 2, p + 1.4,
                    f"{p:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                )
        ax.axhline(100.0, color="#0D9488", ls="--", lw=1.4, label="Fair-MMR (C=100) = 100%")
        ax.set_xticks(x)
        ax.set_xticklabels([rn for rn, _ in regimes], fontsize=8.8, fontweight="bold")
        ax.set_ylabel("3D HV (% of Fair-MMR C=100, ↑ better)")
        ax.set_title("LS vs. EPO Across All 4 Operating Regimes")
        ax.set_ylim(0, max(118.0, max_pct * 1.20))
        ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, facecolor="white")

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(plot_dir / "10_exp03_ls_vs_epo_ablation.png")
        plt.close(fig)

