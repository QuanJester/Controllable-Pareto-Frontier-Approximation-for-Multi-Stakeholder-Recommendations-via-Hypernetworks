"""Experiment 02: Hybrid PE-PHN(0.5) + MMR vs. LightGCN + MMR at C=100 and C=500.

Tests the key reviewer question:
  Does increasing LightGCN+MMR's candidate pool from C=100 to C=500 close the gap
  against Hybrid PE-PHN(0.5) + MMR, or does Hybrid still dominate at high ILD / HV?

Clear step-by-step pipeline in `main()`:
  1. step1_load_data_and_backbone()        - Load Gowalla, converged_gcn_param, Base metrics
  2. step2_train_pephn_model()             - Train PE-PHN (seed 2020, 25 ep, Grad-Norm + Z-Score Div)
  3. step3_evaluate_mmr_c100_and_c500()    - LightGCN + MMR at C=100 and C=500
  4. step4_evaluate_hybrid_c100_and_c500() - Hybrid PE-PHN(0.5) + MMR at C=100 and C=500
  5. step5_compute_hypervolumes()          - Dual-reference 2D Hypervolume (Ref1 & Ref2)
  6. step6_save_report_and_plot()          - Save JSON + 05_hybrid_vs_mmr_c500.png
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Dirichlet

PE_PHN_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PE_PHN_DIR.parent.parent.parent
DATA_PATH = REPO_ROOT / "data" / "raw" / "LightGCN" / "gowalla"
CONVERGED_EMB_PATH = PE_PHN_DIR / "saved_embeddings" / "converged_gcn_param.pt"
PEPHN_CKPT_PATH = PE_PHN_DIR / "checkpoints" / "pephn_gowalla_seed2020.pt"
PLOT_DIR = PE_PHN_DIR / "plots"
REPORT_DIR = PE_PHN_DIR / "reports"
REPORT_PATH = REPORT_DIR / "exp02_hybrid_vs_mmr_c500.json"

sys.path.insert(0, str(PE_PHN_DIR))

from pe_phn import PE_PHN  # noqa: E402
from train_lightgcn import LightGCNDataLoader  # noqa: E402
from utils import (  # noqa: E402
    EvalContext,
    bpr_loss_fn,
    compute_hypervolume_2d,
    evaluate_embeddings,
    evaluate_mmr_sweep,
    generate_exp02_plot,
    measure_initial_grad_norms,
    precompute_nontrain_candidates,
    zscore_diversity_loss,
)

MMR_LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0]


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Step 1: Load Gowalla graph, converged_gcn_param, and Base LightGCN metrics
# ---------------------------------------------------------------------------
def step1_load_data_and_backbone(device: torch.device) -> Dict:
    print("\n[Step 1] Loading Gowalla dataset & converged_gcn_param backbone...")
    loader = LightGCNDataLoader(str(DATA_PATH), device=device)
    graph = loader.get_sparse_graph()
    eval_ctx = EvalContext.build(loader, k=20)

    ckpt = torch.load(str(CONVERGED_EMB_PATH), map_location="cpu", weights_only=True)
    e0 = torch.cat([ckpt["embedding_user"], ckpt["embedding_item"]], dim=0)

    with torch.no_grad():
        e_base = PE_PHN._propagate(graph.to(device), e0.to(device), n_layers=3)
        e_base_u, e_base_i = torch.split(e_base, [loader.n_users, loader.m_items], dim=0)
        e_base_items_norm = F.normalize(e_base_i, p=2, dim=1)

    base_raw = evaluate_embeddings(e_base_u, e_base_i, loader, eval_ctx, e_base_items_norm, use_sigmoid=False)
    print(f"  Base LightGCN (raw): Rec={base_raw['recall']:.4f} | NDCG={base_raw['ndcg']:.4f} | "
          f"ILD={base_raw['ild']:.4f} | Cov={base_raw['coverage']:.4f}")

    cand_pool = precompute_nontrain_candidates(e_base_u, e_base_i, loader, cand_k=100, user_batch_size=500)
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
        "base_raw": base_raw,
    }


# ---------------------------------------------------------------------------
# Step 2: Train PE-PHN (seed 2020, 25 epochs, Grad-Norm + Z-Score Div)
# ---------------------------------------------------------------------------
def step2_train_pephn_model(
    ctx: Dict,
    seed: int = 2020,
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 4096,
) -> Dict:
    print(f"\n[Step 2] Training PE-PHN (seed={seed}, {epochs} epochs, Grad-Norm + Z-Score Div)...")
    device = ctx["device"]
    loader = ctx["loader"]
    _set_seed(seed)

    model = PE_PHN(
        n_tasks=2, high_dim=64, pretrained_weights=ctx["e0"],
        rank=16, emb_path=str(CONVERGED_EMB_PATH),
    ).to(device)
    model.precompute_graph(ctx["graph"], n_layers=3)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 41792, f"Expected 41,792 trainable params, got {n_params}"

    init_triples = loader.sample_bpr_triples()
    gcal = measure_initial_grad_norms(
        model, init_triples, ctx["cand_pool"], ctx["e_base_items_norm"],
        device=device, batch_size=batch_size, n_batches=5, c_sub=50, tau=1.0,
    )
    g_bpr_0, g_div_0 = gcal["g_bpr_0"], gcal["g_div_0"]
    print(f"  params={n_params} | g_bpr_0={g_bpr_0:.3e} | g_div_0={g_div_0:.3e} | beta={gcal['beta_bpr_over_div']:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dirichlet = Dirichlet(torch.tensor([1.0, 1.0], device=device))

    last_ysq = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        triples = init_triples if ep == 1 else loader.sample_bpr_triples()
        triples = triples[np.random.permutation(len(triples))]
        u_all = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
        p_all = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
        n_all = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

        bpr_l = div_l = ysq_l = 0.0
        nb = 0
        for start in range(0, len(u_all), batch_size):
            end = start + batch_size
            bu, bp, bn = u_all[start:end], p_all[start:end], n_all[start:end]
            ray = dirichlet.sample()
            u_emb, i_emb = model.predict(ray)
            loss_bpr = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
            loss_div, sum_y_sq = zscore_diversity_loss(
                u_emb, i_emb, ctx["e_base_items_norm"], bu, ctx["cand_pool"], c_sub=50, tau=1.0
            )
            total_loss = ray[0] * (loss_bpr / g_bpr_0) + ray[1] * (loss_div / g_div_0)
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            bpr_l += float(loss_bpr.detach().item())
            div_l += float(loss_div.detach().item())
            ysq_l += float(sum_y_sq.detach().item())
            nb += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        last_ysq = ysq_l / nb
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    ep {ep:2d}/{epochs} | bpr={bpr_l/nb:.4f} | div={div_l/nb:.4f} | "
                  f"sum_y2={last_ysq:.4f} | {time.perf_counter() - t0:.2f}s")

    assert last_ysq < 0.85, f"Softmax shortcut detected: sum_y2={last_ysq}"

    # Save trained PE-PHN trainable state for fast future experiments
    PEPHN_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "MLP": model.MLP.state_dict(),
        "weight_generator": model.weight_generator.state_dict(),
        "seed": seed,
        "epochs": epochs,
        "trainable_params": n_params,
    }, str(PEPHN_CKPT_PATH))
    print(f"  Saved PE-PHN weights -> {PEPHN_CKPT_PATH}")

    # Evaluate Retrieval-Only PE-PHN across 9 rays
    model.eval()
    eval_p_divs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    pephn_rays = []
    with torch.no_grad():
        for p_div in eval_p_divs:
            uf, itf = model.predict(torch.tensor([1.0 - p_div, p_div], device=device))
            m = evaluate_embeddings(uf, itf, loader, ctx["eval_ctx"], ctx["e_base_items_norm"], use_sigmoid=False)
            m["p_div"] = p_div
            pephn_rays.append(m)

    return {"model": model, "pephn_rays": pephn_rays, "trainable_params": n_params, "final_sum_y_sq": last_ysq}


# ---------------------------------------------------------------------------
# Step 3: Evaluate LightGCN + MMR at C=100 and C=500
# ---------------------------------------------------------------------------
def step3_evaluate_mmr_c100_and_c500(ctx: Dict) -> Dict:
    print("\n[Step 3] Evaluating LightGCN + MMR at C=100 and C=500...")
    t0 = time.perf_counter()
    mmr_c100 = evaluate_mmr_sweep(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=100, lambdas=MMR_LAMBDAS, user_batch_size=250,
    )
    print(f"  LightGCN + MMR (C=100) done in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    mmr_c500 = evaluate_mmr_sweep(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=500, lambdas=MMR_LAMBDAS, user_batch_size=100,
    )
    print(f"  LightGCN + MMR (C=500) done in {time.perf_counter() - t1:.2f}s")

    for lam in MMR_LAMBDAS:
        k = str(float(lam))
        m1, m5 = mmr_c100[k], mmr_c500[k]
        print(f"    lam={lam:.1f} | C100: Rec={m1['recall']:.4f}, ILD={m1['ild']:.4f} | "
              f"C500: Rec={m5['recall']:.4f}, ILD={m5['ild']:.4f}")
    return {"mmr_c100": mmr_c100, "mmr_c500": mmr_c500}


# ---------------------------------------------------------------------------
# Step 4: Evaluate Hybrid PE-PHN(0.5) + MMR at C=100 and C=500
# ---------------------------------------------------------------------------
def step4_evaluate_hybrid_c100_and_c500(ctx: Dict, model: PE_PHN) -> Dict:
    print("\n[Step 4] Evaluating Hybrid PE-PHN(0.5) + MMR at C=100 and C=500...")
    with torch.no_grad():
        uh, ih = model.predict(torch.tensor([0.5, 0.5], device=ctx["device"]))

    t0 = time.perf_counter()
    hyb_c100 = evaluate_mmr_sweep(
        uh, ih, ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=100, lambdas=MMR_LAMBDAS, user_batch_size=250,
    )
    print(f"  Hybrid PE-PHN(0.5) + MMR (C=100) done in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    hyb_c500 = evaluate_mmr_sweep(
        uh, ih, ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=500, lambdas=MMR_LAMBDAS, user_batch_size=100,
    )
    print(f"  Hybrid PE-PHN(0.5) + MMR (C=500) done in {time.perf_counter() - t1:.2f}s")

    for lam in MMR_LAMBDAS:
        k = str(float(lam))
        h1, h5 = hyb_c100[k], hyb_c500[k]
        print(f"    lam={lam:.1f} | Hyb100: Rec={h1['recall']:.4f}, ILD={h1['ild']:.4f} | "
              f"Hyb500: Rec={h5['recall']:.4f}, ILD={h5['ild']:.4f}")
    return {"hybrid_c100": hyb_c100, "hybrid_c500": hyb_c500}


# ---------------------------------------------------------------------------
# Step 5: Compute dual-reference 2D Hypervolume for all 5 methods
# ---------------------------------------------------------------------------
def step5_compute_hypervolumes(
    pephn_rays: List[Dict],
    mmr_c100: Dict,
    mmr_c500: Dict,
    hyb_c100: Dict,
    hyb_c500: Dict,
) -> Dict:
    print("\n[Step 5] Computing dual-reference 2D Hypervolume (Recall@20 × ILD@20)...")
    pts = {
        "pephn": [(r["recall"], r["ild"]) for r in pephn_rays],
        "mmr_c100": [(m["recall"], m["ild"]) for m in mmr_c100.values()],
        "mmr_c500": [(m["recall"], m["ild"]) for m in mmr_c500.values()],
        "hybrid_c100": [(m["recall"], m["ild"]) for m in hyb_c100.values()],
        "hybrid_c500": [(m["recall"], m["ild"]) for m in hyb_c500.values()],
    }
    ref1 = (0.0, 0.0)
    ref2 = (0.10, 0.15)
    hv = {
        "ref1": list(ref1),
        "ref2": list(ref2),
        "ref1_hv": {k: compute_hypervolume_2d(v, ref1)[0] for k, v in pts.items()},
        "ref2_hv": {k: compute_hypervolume_2d(v, ref2)[0] for k, v in pts.items()},
    }
    print("  Ref1 (0.0, 0.0):", {k: round(v, 5) for k, v in hv["ref1_hv"].items()})
    print("  Ref2 (0.10, 0.15):", {k: round(v, 5) for k, v in hv["ref2_hv"].items()})
    return hv


# ---------------------------------------------------------------------------
# Step 6: Save JSON report & render 05_hybrid_vs_mmr_c500.png
# ---------------------------------------------------------------------------
def step6_save_report_and_plot(report: Dict, report_path: Path, plot_dir: Path):
    print("\n[Step 6] Saving JSON report & plot...")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    generate_exp02_plot(report, plot_dir)
    print(f"  Saved report -> {report_path}")
    print(f"  Saved plot   -> {plot_dir / '05_hybrid_vs_mmr_c500.png'}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== EXP02: Hybrid PE-PHN(0.5)+MMR vs. LightGCN+MMR (C=100 & C=500) [{device_name}] ===")

    ctx = step1_load_data_and_backbone(device)
    pe = step2_train_pephn_model(ctx, seed=2020, epochs=25, lr=1e-3, batch_size=4096)
    mmr = step3_evaluate_mmr_c100_and_c500(ctx)
    hyb = step4_evaluate_hybrid_c100_and_c500(ctx, pe["model"])
    hv = step5_compute_hypervolumes(
        pe["pephn_rays"], mmr["mmr_c100"], mmr["mmr_c500"], hyb["hybrid_c100"], hyb["hybrid_c500"]
    )

    report = {
        "experiment": "exp02_hybrid_vs_mmr_c500",
        "device_name": device_name,
        "dataset": "gowalla",
        "trainable_params": pe["trainable_params"],
        "final_sum_y_sq": pe["final_sum_y_sq"],
        "base_lightgcn_raw": ctx["base_raw"],
        "pephn_rays": pe["pephn_rays"],
        "mmr_c100": mmr["mmr_c100"],
        "mmr_c500": mmr["mmr_c500"],
        "hybrid_c100": hyb["hybrid_c100"],
        "hybrid_c500": hyb["hybrid_c500"],
        "hypervolume": hv,
    }
    step6_save_report_and_plot(report, REPORT_PATH, PLOT_DIR)
    print("\n=== EXP02 COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
