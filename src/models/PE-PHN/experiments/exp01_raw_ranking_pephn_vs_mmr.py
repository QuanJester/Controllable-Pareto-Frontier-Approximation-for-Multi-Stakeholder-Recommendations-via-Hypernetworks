"""Experiment 01: Raw Ranking (No Sigmoid) PE-PHN vs. MMR on Converged Gowalla LightGCN.

How this file is organized:
  Every step of the experiment is its own function. Read `main()` from top to bottom
  to follow the exact scientific workflow step by step:
    1. step1_load_data_and_backbone()   - Load Gowalla graph & converged_gcn_param.pt
    2. step2_audit_base_lightgcn()      - Audit Raw vs. Legacy Sigmoid + Shuffle Test
    3. step3_run_mmr_baseline()         - Sweep greedy MMR (C=100, 9 lambdas)
    4. step4_train_and_eval_pephn()     - Train PE-PHN (3 seeds, Grad-Norm + Z-Score Div)
                                          & evaluate Raw, Shuffle Test, Sigmoid Audit, Core Interp
    5. step5_run_hybrid_pephn_mmr()     - Hybrid PE-PHN(0.5) + MMR(C=100)
    6. step6_compute_hypervolume()      - Dual-reference 2D Hypervolume (Ref1 & Ref2)
    7. step7_benchmark_serving_latency()- Per-user (batch=1) & per-batch (1..500), GPU + CPU
    8. step8_save_report_and_plots()    - Save JSON report + 4 publication-grade 300-DPI PNGs
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Dirichlet

# Portable relative project paths (no hardcoded drive letters)
PE_PHN_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PE_PHN_DIR.parent.parent.parent
DATA_PATH = REPO_ROOT / "data" / "raw" / "LightGCN" / "gowalla"
CONVERGED_EMB_PATH = PE_PHN_DIR / "saved_embeddings" / "converged_gcn_param.pt"
PLOT_DIR = PE_PHN_DIR / "plots"
REPORT_DIR = PE_PHN_DIR / "reports"
REPORT_PATH = REPORT_DIR / "exp01_raw_ranking_pephn_vs_mmr.json"

sys.path.insert(0, str(PE_PHN_DIR))

from pe_phn import PE_PHN  # noqa: E402
from train_lightgcn import LightGCNDataLoader  # noqa: E402
from utils import (  # noqa: E402
    EvalContext,
    benchmark_serving_latency,
    bpr_loss_fn,
    compute_hypervolume_2d,
    evaluate_embeddings,
    evaluate_mmr_sweep,
    generate_exp01_plots,
    measure_initial_grad_norms,
    precompute_nontrain_candidates,
    predict_linear_core_interp,
    run_shuffle_invariance_test,
    zscore_diversity_loss,
)

METRIC_KEYS = ["recall", "precision", "ndcg", "f1", "ild", "coverage", "top20_exact_tie_pct", "top20_sigmoid_1_pct"]


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _aggregate_seed_dicts(per_seed: List[Dict[float, Dict[str, float]]], p_divs: List[float]) -> List[Dict]:
    summary = []
    for p_div in p_divs:
        row = {"p_div": p_div}
        for key in METRIC_KEYS:
            vals = [s[p_div][key] for s in per_seed]
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals))
        summary.append(row)
    return summary


# ---------------------------------------------------------------------------
# Step 1: Load Gowalla graph, converged LightGCN backbone, and candidate pool
# ---------------------------------------------------------------------------
def step1_load_data_and_backbone(device: torch.device, emb_path: Path = CONVERGED_EMB_PATH) -> Dict:
    print("\n[Step 1] Loading Gowalla dataset & converged_gcn_param backbone...")
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing converged backbone: {emb_path}")

    loader = LightGCNDataLoader(str(DATA_PATH), device=device)
    graph = loader.get_sparse_graph()
    eval_ctx = EvalContext.build(loader, k=20)

    ckpt = torch.load(str(emb_path), map_location="cpu", weights_only=True)
    e0 = torch.cat([ckpt["embedding_user"], ckpt["embedding_item"]], dim=0)

    with torch.no_grad():
        e_base = PE_PHN._propagate(graph.to(device), e0.to(device), n_layers=3)
        e_base_u, e_base_i = torch.split(e_base, [loader.n_users, loader.m_items], dim=0)
        e_base_items_norm = F.normalize(e_base_i, p=2, dim=1)

    t0 = time.perf_counter()
    cand_pool = precompute_nontrain_candidates(e_base_u, e_base_i, loader, cand_k=100, user_batch_size=500)
    print(f"  Built non-train top-100 candidate pool {tuple(cand_pool.shape)} in {time.perf_counter() - t0:.2f}s")

    return {
        "device": device,
        "loader": loader,
        "graph": graph,
        "eval_ctx": eval_ctx,
        "e0": e0,
        "e_base_u": e_base_u,
        "e_base_i": e_base_i,
        "e_base_items_norm": e_base_items_norm,
        "cand_pool": cand_pool,
        "emb_path": str(emb_path),
        "backbone_metadata": ckpt.get("metadata", {}),
    }


# ---------------------------------------------------------------------------
# Step 2: Audit Base LightGCN (Raw vs. Legacy Sigmoid + Shuffle Invariance)
# ---------------------------------------------------------------------------
def step2_audit_base_lightgcn(ctx: Dict) -> Dict:
    print("\n[Step 2] Auditing Base LightGCN (Raw vs. Legacy Sigmoid + Shuffle Test)...")
    base_raw = evaluate_embeddings(
        ctx["e_base_u"], ctx["e_base_i"], ctx["loader"], ctx["eval_ctx"],
        ctx["e_base_items_norm"], use_sigmoid=False,
    )
    base_sig = evaluate_embeddings(
        ctx["e_base_u"], ctx["e_base_i"], ctx["loader"], ctx["eval_ctx"],
        ctx["e_base_items_norm"], use_sigmoid=True,
    )
    shuf_diff = run_shuffle_invariance_test(
        ctx["e_base_u"], ctx["e_base_i"], ctx["loader"], ctx["eval_ctx"],
        ctx["e_base_items_norm"], ref_metrics=base_raw,
    )
    print(f"  Base Raw     : Rec={base_raw['recall']:.5f} | NDCG={base_raw['ndcg']:.5f} | "
          f"ILD={base_raw['ild']:.5f} | Cov={base_raw['coverage']:.5f} | ties={base_raw['top20_exact_tie_pct']}%")
    print(f"  Base Sigmoid : Rec={base_sig['recall']:.5f} | NDCG={base_sig['ndcg']:.5f} | "
          f"ILD={base_sig['ild']:.5f} | Cov={base_sig['coverage']:.5f} | score==1.0: {base_sig['top20_sigmoid_1_pct']}%")
    print(f"  Shuffle test : max |diff| = {shuf_diff:.3e} (PASS)")
    return {"base_raw": base_raw, "base_sigmoid": base_sig, "shuffle_max_diff": shuf_diff}


# ---------------------------------------------------------------------------
# Step 3: Run greedy MMR (C=100) baseline across 9 lambda values
# ---------------------------------------------------------------------------
def step3_run_mmr_baseline(ctx: Dict) -> Dict[str, Dict[str, float]]:
    print("\n[Step 3] Running MMR (C=100) baseline across 9 trade-off lambdas...")
    lambdas = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0]
    t0 = time.perf_counter()
    mmr_results = evaluate_mmr_sweep(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=100, lambdas=lambdas,
    )
    print(f"  Finished 9 MMR lambdas in {time.perf_counter() - t0:.2f}s")
    for lam in lambdas:
        m = mmr_results[str(float(lam))]
        print(f"    lam={lam:.1f} | Rec={m['recall']:.4f} | Prec={m['precision']:.4f} | "
              f"NDCG={m['ndcg']:.4f} | ILD={m['ild']:.4f} | Cov={m['coverage']:.4f}")
    return mmr_results


# ---------------------------------------------------------------------------
# Step 4: Train & evaluate PE-PHN (3 seeds, Grad-Norm + Z-Score Div)
# ---------------------------------------------------------------------------
def _verify_pephn_integrity(model: PE_PHN, graph: torch.Tensor, device: torch.device) -> float:
    """Assert exact 41,792 trainable params & equivalence to explicit 3-layer sparse.mm."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 41792, f"Expected 41,792 trainable params, got {n_params}"

    ray = torch.tensor([0.3, 0.7], device=device)
    u0, i0 = model.predict(ray)
    init_diff = (torch.cat([u0, i0], dim=0) - model.E_base).abs().max().item()
    assert init_diff == 0.0, f"Zero-Init broken: max diff={init_diff}"

    # Check equivalence on temporary non-zero perturbation, then restore zero-init
    saved = [(l.weight.data.clone(), l.bias.data.clone()) for l in model.weight_generator]
    with torch.no_grad():
        for l in model.weight_generator:
            torch.nn.init.normal_(l.weight, std=0.05)
            torch.nn.init.normal_(l.bias, std=0.05)
        uf, itf = model.predict(ray)
        e_fast = torch.cat([uf, itf], dim=0)
        e_exp = PE_PHN._propagate(graph.to(device), model.forward(ray), n_layers=3)
        rel_err = float((e_fast - e_exp).norm().item() / (e_exp.norm().item() + 1e-12))
        for l, (w, b) in zip(model.weight_generator, saved):
            l.weight.data.copy_(w)
            l.bias.data.copy_(b)
    assert rel_err < 1e-5, f"Precompute equivalence failed: rel_err={rel_err:.3e}"
    return rel_err


def step4_train_and_eval_pephn(
    ctx: Dict,
    seeds: List[int],
    epochs: int,
    lr: float,
    batch_size: int,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Dict:
    print(f"\n[Step 4] Training PE-PHN ({len(seeds)} seeds × {epochs} epochs, lr={lr}, Grad-Norm + Z-Score Div)...")
    device = ctx["device"]
    loader = ctx["loader"]
    eval_ctx = ctx["eval_ctx"]
    eval_p_divs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]

    raw_by_seed, sig_by_seed, interp_by_seed = [], [], []
    histories, grad_cals = [], []
    seed0_model = None
    equiv_rel_err = None

    for s_idx, seed in enumerate(seeds):
        print(f"\n  >>> Seed {seed} ({s_idx + 1}/{len(seeds)})")
        _set_seed(seed)
        model = PE_PHN(
            n_tasks=2, high_dim=64, pretrained_weights=ctx["e0"],
            rank=16, emb_path=ctx["emb_path"],
        ).to(device)
        model.precompute_graph(ctx["graph"], n_layers=3)

        if s_idx == 0:
            equiv_rel_err = _verify_pephn_integrity(model, ctx["graph"], device)
            print(f"  Verified PE_PHN: 41,792 params | Zero-Init diff=0.0 | precompute rel_err={equiv_rel_err:.3e}")

        init_triples = loader.sample_bpr_triples()
        gcal = measure_initial_grad_norms(
            model, init_triples, ctx["cand_pool"], ctx["e_base_items_norm"],
            device=device, batch_size=batch_size, n_batches=5, c_sub=c_sub, tau=tau,
        )
        grad_cals.append(gcal)
        g_bpr_0, g_div_0 = gcal["g_bpr_0"], gcal["g_div_0"]
        print(f"  init grad norms: g_bpr={g_bpr_0:.3e}, g_div={g_div_0:.3e}, beta={gcal['beta_bpr_over_div']:.4f} "
              f"(old value ratio={gcal['value_ratio_div_over_bpr']:.1f}×)")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        dirichlet = Dirichlet(torch.tensor([1.0, 1.0], device=device))
        hist = {"epoch": [], "total_loss": [], "bpr_loss": [], "div_loss": [], "sum_y_sq": [], "epoch_sec": []}

        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.perf_counter()
            triples = init_triples if ep == 1 else loader.sample_bpr_triples()
            triples = triples[np.random.permutation(len(triples))]
            u_all = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
            p_all = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
            n_all = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

            tot_l = bpr_l = div_l = ysq_l = 0.0
            n_batches = 0
            for start in range(0, len(u_all), batch_size):
                end = start + batch_size
                bu, bp, bn = u_all[start:end], p_all[start:end], n_all[start:end]
                ray = dirichlet.sample()
                u_emb, i_emb = model.predict(ray)

                loss_bpr = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
                loss_div, sum_y_sq = zscore_diversity_loss(
                    u_emb, i_emb, ctx["e_base_items_norm"], bu, ctx["cand_pool"], c_sub=c_sub, tau=tau
                )
                total_loss = ray[0] * (loss_bpr / g_bpr_0) + ray[1] * (loss_div / g_div_0)

                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                tot_l += float(total_loss.detach().item())
                bpr_l += float(loss_bpr.detach().item())
                div_l += float(loss_div.detach().item())
                ysq_l += float(sum_y_sq.detach().item())
                n_batches += 1

            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_sec = time.perf_counter() - t0
            hist["epoch"].append(ep)
            hist["total_loss"].append(tot_l / n_batches)
            hist["bpr_loss"].append(bpr_l / n_batches)
            hist["div_loss"].append(div_l / n_batches)
            hist["sum_y_sq"].append(ysq_l / n_batches)
            hist["epoch_sec"].append(ep_sec)

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"    ep {ep:2d}/{epochs} | bpr={bpr_l/n_batches:.4f} | "
                      f"div={div_l/n_batches:.4f} | sum_y2={ysq_l/n_batches:.4f} | {ep_sec:.2f}s")

        histories.append(hist)
        if s_idx == 0:
            seed0_model = model

        model.eval()
        s_raw, s_sig, s_lin = {}, {}, {}
        with torch.no_grad():
            for p_div in eval_p_divs:
                ray = torch.tensor([1.0 - p_div, p_div], device=device)
                uf, itf = model.predict(ray)
                s_raw[p_div] = evaluate_embeddings(uf, itf, loader, eval_ctx, ctx["e_base_items_norm"], use_sigmoid=False)
                s_sig[p_div] = evaluate_embeddings(uf, itf, loader, eval_ctx, ctx["e_base_items_norm"], use_sigmoid=True)
                ul, itl = predict_linear_core_interp(model, p_div)
                s_lin[p_div] = evaluate_embeddings(ul, itl, loader, eval_ctx, ctx["e_base_items_norm"], use_sigmoid=False)
        raw_by_seed.append(s_raw)
        sig_by_seed.append(s_sig)
        interp_by_seed.append(s_lin)

    # Shuffle invariance check on trained PE-PHN (p_div = 1.0)
    with torch.no_grad():
        uf1, itf1 = seed0_model.predict(torch.tensor([0.0, 1.0], device=device))
        pe_shuf_diff = run_shuffle_invariance_test(
            uf1, itf1, loader, eval_ctx, ctx["e_base_items_norm"], ref_metrics=raw_by_seed[0][1.0]
        )
    print(f"\n  PE-PHN(1.0) Shuffle test: max |diff| = {pe_shuf_diff:.3e} (PASS)")

    raw_summary = _aggregate_seed_dicts(raw_by_seed, eval_p_divs)
    sig_summary = _aggregate_seed_dicts(sig_by_seed, eval_p_divs)
    lin_summary = _aggregate_seed_dicts(interp_by_seed, eval_p_divs)

    print("\n  --- PE-PHN Raw Ranking Summary (3 seeds mean ± std) ---")
    for r in raw_summary:
        print(f"    p_div={r['p_div']:.1f} | Rec={r['recall_mean']:.4f}±{r['recall_std']:.4f} | "
              f"NDCG={r['ndcg_mean']:.4f} | ILD={r['ild_mean']:.4f}±{r['ild_std']:.4f} | "
              f"Cov={r['coverage_mean']:.4f} | ties={r['top20_exact_tie_pct_mean']:.3f}%")

    return {
        "seed0_model": seed0_model,
        "equiv_rel_err": equiv_rel_err,
        "shuffle_max_diff": pe_shuf_diff,
        "raw_summary": raw_summary,
        "sigmoid_summary": sig_summary,
        "linear_interp_summary": lin_summary,
        "histories": histories,
        "grad_calibrations": grad_cals,
        "trainable_params": sum(p.numel() for p in seed0_model.parameters() if p.requires_grad),
    }


# ---------------------------------------------------------------------------
# Step 5: Hybrid PE-PHN(0.5) + MMR (C=100)
# ---------------------------------------------------------------------------
def step5_run_hybrid_pephn_mmr(ctx: Dict, model: PE_PHN) -> Dict[str, Dict[str, float]]:
    print("\n[Step 5] Running Hybrid PE-PHN(0.5) + MMR(C=100)...")
    hyb_lambdas = [0.9, 0.7, 0.5, 0.3, 0.1]
    with torch.no_grad():
        uh, ih = model.predict(torch.tensor([0.5, 0.5], device=ctx["device"]))
    hyb_results = evaluate_mmr_sweep(
        uh, ih, ctx["e_base_items_norm"], ctx["loader"], ctx["eval_ctx"],
        cand_k=100, lambdas=hyb_lambdas,
    )
    for lam in hyb_lambdas:
        m = hyb_results[str(float(lam))]
        print(f"    hyb lam={lam:.1f} | Rec={m['recall']:.4f} | NDCG={m['ndcg']:.4f} | ILD={m['ild']:.4f} | Cov={m['coverage']:.4f}")
    return hyb_results


# ---------------------------------------------------------------------------
# Step 6: Compute dual-reference 2D Hypervolume (Recall@20, ILD@20)
# ---------------------------------------------------------------------------
def step6_compute_hypervolume(
    pephn_summary: List[Dict],
    interp_summary: List[Dict],
    mmr_results: Dict,
    hybrid_results: Dict,
) -> Dict:
    print("\n[Step 6] Computing dual-reference 2D Hypervolume (Recall@20 × ILD@20)...")
    pts_pe = [(r["recall_mean"], r["ild_mean"]) for r in pephn_summary]
    pts_ln = [(r["recall_mean"], r["ild_mean"]) for r in interp_summary]
    pts_mmr = [(m["recall"], m["ild"]) for m in mmr_results.values()]
    pts_hyb = [(m["recall"], m["ild"]) for m in hybrid_results.values()]

    ref1 = (0.0, 0.0)
    ref2 = (0.10, 0.15)
    hv = {
        "ref1": list(ref1),
        "ref2": list(ref2),
        "ref1_hv": {
            "pephn": compute_hypervolume_2d(pts_pe, ref1)[0],
            "linear_interp": compute_hypervolume_2d(pts_ln, ref1)[0],
            "hybrid": compute_hypervolume_2d(pts_hyb, ref1)[0],
            "mmr_c100": compute_hypervolume_2d(pts_mmr, ref1)[0],
        },
        "ref2_hv": {
            "pephn": compute_hypervolume_2d(pts_pe, ref2)[0],
            "linear_interp": compute_hypervolume_2d(pts_ln, ref2)[0],
            "hybrid": compute_hypervolume_2d(pts_hyb, ref2)[0],
            "mmr_c100": compute_hypervolume_2d(pts_mmr, ref2)[0],
        },
    }
    print("  Ref1 (0.0, 0.0):", {k: round(v, 5) for k, v in hv["ref1_hv"].items()})
    print("  Ref2 (0.10, 0.15):", {k: round(v, 5) for k, v in hv["ref2_hv"].items()})
    return hv


# ---------------------------------------------------------------------------
# Step 7: Benchmark serving latency (per-user batch=1 + batch sweep, GPU & CPU)
# ---------------------------------------------------------------------------
def step7_benchmark_serving_latency(ctx: Dict, model: PE_PHN) -> Dict:
    print("\n[Step 7] Benchmarking Serving Latency (per-user batch=1 & batch sweep, GPU + CPU)...")
    lat = benchmark_serving_latency(
        model, ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"].test_users, device=ctx["device"],
        batch_sizes=[1, 8, 32, 128, 500],
    )
    gpu_pu = lat["gpu"]["per_user_batch1"]
    cpu_pu = lat["cpu"]["per_user_batch1"]
    print(f"  1-time ray adapt: GPU={lat['pephn_adapt_gpu_ms']:.2f} ms | CPU={lat['pephn_adapt_cpu_ms']:.2f} ms")
    print(f"  GPU batch=1 mean/p95: PE-PHN={gpu_pu['pephn']['mean_ms']:.3f}/{gpu_pu['pephn']['p95_ms']:.3f} ms | "
          f"MMR C=100={gpu_pu['mmr_c100']['mean_ms']:.3f}/{gpu_pu['mmr_c100']['p95_ms']:.3f} ms | "
          f"MMR C=500={gpu_pu['mmr_c500']['mean_ms']:.3f}/{gpu_pu['mmr_c500']['p95_ms']:.3f} ms")
    print(f"  CPU batch=1 mean/p95: PE-PHN={cpu_pu['pephn']['mean_ms']:.3f}/{cpu_pu['pephn']['p95_ms']:.3f} ms | "
          f"MMR C=100={cpu_pu['mmr_c100']['mean_ms']:.3f}/{cpu_pu['mmr_c100']['p95_ms']:.3f} ms | "
          f"MMR C=500={cpu_pu['mmr_c500']['mean_ms']:.3f}/{cpu_pu['mmr_c500']['p95_ms']:.3f} ms")
    return lat


# ---------------------------------------------------------------------------
# Step 8: Save JSON report & render all 4 publication-grade 300-DPI plots
# ---------------------------------------------------------------------------
def step8_save_report_and_plots(report: Dict, report_path: Path, plot_dir: Path, skip_plots: bool = False):
    print("\n[Step 8] Saving JSON report & generating 4 plots...")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved report -> {report_path}")

    if not skip_plots:
        generate_exp01_plots(report, plot_dir)
        print(f"  Saved 4 plots -> {plot_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Experiment 01: Raw Ranking PE-PHN vs. MMR")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2020, 2021, 2022])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--skip_plots", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== EXP01: Raw Ranking PE-PHN vs. MMR ({device_name}) ===")

    # Clear step-by-step experimental pipeline:
    ctx = step1_load_data_and_backbone(device)
    base_audit = step2_audit_base_lightgcn(ctx)
    mmr_results = step3_run_mmr_baseline(ctx)
    pe_res = step4_train_and_eval_pephn(ctx, args.seeds, args.epochs, args.lr, args.batch_size)
    hybrid_results = step5_run_hybrid_pephn_mmr(ctx, pe_res["seed0_model"])
    hv = step6_compute_hypervolume(pe_res["raw_summary"], pe_res["linear_interp_summary"], mmr_results, hybrid_results)
    serving_lat = step7_benchmark_serving_latency(ctx, pe_res["seed0_model"])

    report = {
        "experiment": "exp01_raw_ranking_pephn_vs_mmr",
        "device_name": device_name,
        "dataset": "gowalla",
        "n_users": ctx["loader"].n_users,
        "m_items": ctx["loader"].m_items,
        "trainable_params": pe_res["trainable_params"],
        "precompute_equiv_rel_err": pe_res["equiv_rel_err"],
        "config": {
            "seeds": args.seeds,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "rank": 16,
            "high_dim": 64,
            "c_sub": 50,
            "tau": 1.0,
        },
        "shuffle_invariance_max_diff": {
            "base_lightgcn": base_audit["shuffle_max_diff"],
            "pephn_pdiv_1": pe_res["shuffle_max_diff"],
        },
        "base_lightgcn_raw": base_audit["base_raw"],
        "base_lightgcn_sigmoid": base_audit["base_sigmoid"],
        "mmr_c100": mmr_results,
        "hybrid_pephn_mmr": hybrid_results,
        "pephn_raw_summary": pe_res["raw_summary"],
        "pephn_sigmoid_summary": pe_res["sigmoid_summary"],
        "linear_core_interp_summary": pe_res["linear_interp_summary"],
        "training_histories": pe_res["histories"],
        "grad_calibrations": pe_res["grad_calibrations"],
        "hypervolume": hv,
        "serving_latency": serving_lat,
    }
    step8_save_report_and_plots(report, REPORT_PATH, PLOT_DIR, skip_plots=args.skip_plots)
    print("\n=== EXP01 COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
