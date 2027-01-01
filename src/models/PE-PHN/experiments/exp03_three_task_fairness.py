"""Experiment 03: 3-Task Multi-Stakeholder PE-PHN (Accuracy + Diversity + 80/20 Producer Fairness).

Uses the exact unmodified `PE_PHN` architecture from `pe_phn.py` with `n_tasks = 3`
(only +64 trainable parameters: 41,792 -> 41,856!).

Clear 10-step workflow in `main()` (supports `--reuse_existing` to reuse verified LS/MMR/Fair-MMR/Hybrid/Latency):
  1. step1_load_data_backbone_and_groups()    - Gowalla, converged_gcn_param, 80/20 head/tail split, top-200 pool
  2. step2_eval_base_lightgcn()               - Raw-score Base LightGCN (all 3 axes + 1-Gini)
  3. step3_eval_mmr_c100_and_c500()           - LightGCN + 2-term MMR at C=100 & C=500 (9 lambdas)
  4. step3b_eval_fair_mmr_c100_and_c500()     - LightGCN + 3-term Fair-MMR (Binary Tail 80/20, 15 simplex rays)
  5. step4_train_and_eval_pephn_3task()       - 3 seeds × 25 ep, 3-task Grad-Norm LS, 15 simplex rays,
                                                3-Corner Linear Core Interp, Shuffle Invariance Test
  6. step4b_train_and_eval_pephn_3task_epo()  - 3 seeds × 25 ep, Exact Pareto Optimal (EPO) LP solver ablation
  7. step5_eval_3d_hybrid_c100_and_c500()     - 3D Hybrid along 4 Fairness anchors × 5 MMR lambdas (C=100 & C=500)
  8. step6_compute_3d_hypervolumes()          - Exact 3D HV + Recall-constrained practical sweep (incl. EPO)
  9. step7_benchmark_gpu_serving_latency()    - GPU-only latency: PE-PHN (fixed/dyn), Hybrid, MMR, Fair-MMR
 10. step8_save_report_and_plots()            - Save JSON + plots 06, 07, 08, 09, 10 (300 DPI)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Dirichlet

PE_PHN_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PE_PHN_DIR.parent.parent.parent
DATA_PATH = REPO_ROOT / "data" / "raw" / "LightGCN" / "gowalla"
CONVERGED_EMB_PATH = PE_PHN_DIR / "saved_embeddings" / "converged_gcn_param.pt"
PEPHN_3TASK_CKPT = PE_PHN_DIR / "checkpoints" / "pephn_3task_gowalla_seed2020.pt"
PEPHN_3TASK_EPO_CKPT = PE_PHN_DIR / "checkpoints" / "pephn_3task_epo_gowalla_seed2020.pt"
PLOT_DIR = PE_PHN_DIR / "plots"
REPORT_DIR = PE_PHN_DIR / "reports"
REPORT_PATH = REPORT_DIR / "exp03_three_task_fairness.json"

sys.path.insert(0, str(PE_PHN_DIR))

from pe_phn import PE_PHN  # noqa: E402
from train_lightgcn import LightGCNDataLoader  # noqa: E402
from utils import (  # noqa: E402
    EvalContext,
    benchmark_gpu_serving_latency_3way,
    bpr_loss_fn,
    build_head_tail_mask,
    compute_hypervolume_3d,
    epo_backward_step,
    evaluate_embeddings,
    evaluate_fair_mmr_simplex,
    evaluate_mmr_sweep,
    fair_mmr_greedy_batch,
    generate_exp03_plots,
    measure_initial_grad_norms_3task,
    mmr_greedy_batch,
    precompute_nontrain_candidates,
    predict_3corner_core_interp,
    run_shuffle_invariance_test,
    solve_epo_alpha,
    zscore_div_and_fairness_losses,
)

MMR_LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0]
HYBRID_ANCHORS = [
    (0.75, 0.25, 0.00),
    (0.50, 0.17, 0.33),
    (0.25, 0.08, 0.67),
    (0.00, 0.00, 1.00),
]
HYBRID_LAMBDAS = [0.9, 0.7, 0.5, 0.3, 0.1]
METRIC_KEYS = [
    "recall", "precision", "ndcg", "f1", "ild", "coverage",
    "tail_share", "one_minus_gini", "top20_exact_tie_pct",
]


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _build_simplex_grid(steps: int = 4) -> List[Tuple[float, float, float]]:
    """Uniform simplex grid: (i+j+k == steps) -> 15 rays for steps=4."""
    rays = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            rays.append((round(i / steps, 4), round(j / steps, 4), round(k / steps, 4)))
    return rays


def _aggregate_simplex(per_seed: List[List[Dict]], rays: List[Tuple[float, float, float]]) -> List[Dict]:
    summary = []
    for idx, ray in enumerate(rays):
        row = {"ray": list(ray)}
        for key in METRIC_KEYS:
            vals = [s[idx][key] for s in per_seed]
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals))
        summary.append(row)
    return summary


# ---------------------------------------------------------------------------
# Step 1: Load Gowalla, converged_gcn_param, 80/20 Head/Tail split, top-200 pool
# ---------------------------------------------------------------------------
def step1_load_data_backbone_and_groups(device: torch.device) -> Dict:
    print("\n[Step 1] Loading Gowalla, converged_gcn_param, 80/20 Head/Tail split, and top-200 pool...")
    loader = LightGCNDataLoader(str(DATA_PATH), device=device)
    graph = loader.get_sparse_graph()
    eval_ctx = EvalContext.build(loader, k=20)

    is_head_mask, group_stats = build_head_tail_mask(loader, head_top_pct=20.0)
    is_head_mask_t = torch.tensor(is_head_mask.astype(np.float32), device=device)
    print(f"  80/20 split (train.txt only): {group_stats}")

    ckpt = torch.load(str(CONVERGED_EMB_PATH), map_location="cpu", weights_only=True)
    e0 = torch.cat([ckpt["embedding_user"], ckpt["embedding_item"]], dim=0)

    with torch.no_grad():
        e_base = PE_PHN._propagate(graph.to(device), e0.to(device), n_layers=3)
        e_base_u, e_base_i = torch.split(e_base, [loader.n_users, loader.m_items], dim=0)
        e_base_items_norm = F.normalize(e_base_i, p=2, dim=1)

    t0 = time.perf_counter()
    cand_pool = precompute_nontrain_candidates(e_base_u, e_base_i, loader, cand_k=200, user_batch_size=500)
    pool_tail_pct = 100.0 * float((~is_head_mask[cand_pool.cpu().numpy()]).mean())
    print(f"  Top-200 non-train candidate pool built in {time.perf_counter() - t0:.2f}s (tail share: {pool_tail_pct:.2f}%)")

    return {
        "device": device,
        "loader": loader,
        "graph": graph,
        "eval_ctx": eval_ctx,
        "is_head_mask": is_head_mask,
        "is_head_mask_t": is_head_mask_t,
        "group_stats": group_stats,
        "e0": e0,
        "e_base_u": e_base_u,
        "e_base_i": e_base_i,
        "e_base_items_norm": e_base_items_norm,
        "cand_pool": cand_pool,
    }


# ---------------------------------------------------------------------------
# Step 2: Evaluate Base LightGCN across all 3 objectives + 1-Gini
# ---------------------------------------------------------------------------
def step2_eval_base_lightgcn(ctx: Dict) -> Dict[str, float]:
    print("\n[Step 2] Evaluating Base LightGCN (raw scores, NO sigmoid)...")
    base_raw = evaluate_embeddings(
        ctx["e_base_u"], ctx["e_base_i"], ctx["loader"], ctx["eval_ctx"],
        ctx["e_base_items_norm"], use_sigmoid=False, is_head_mask=ctx["is_head_mask"],
    )
    print(f"  Base: Rec={base_raw['recall']:.4f} | NDCG={base_raw['ndcg']:.4f} | "
          f"ILD={base_raw['ild']:.4f} | Tail={base_raw['tail_share']:.4f} | "
          f"1-Gini={base_raw['one_minus_gini']:.4f} | Cov={base_raw['coverage']:.4f}")
    return base_raw


# ---------------------------------------------------------------------------
# Step 3: Evaluate LightGCN + MMR at C=100 and C=500
# ---------------------------------------------------------------------------
def step3_eval_mmr_c100_and_c500(ctx: Dict) -> Dict:
    print("\n[Step 3] Evaluating LightGCN + MMR at C=100 and C=500...")
    t0 = time.perf_counter()
    mmr_c100 = evaluate_mmr_sweep(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=100, lambdas=MMR_LAMBDAS,
        user_batch_size=250, is_head_mask=ctx["is_head_mask"],
    )
    print(f"  MMR (C=100) done in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    mmr_c500 = evaluate_mmr_sweep(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], cand_k=500, lambdas=MMR_LAMBDAS,
        user_batch_size=100, is_head_mask=ctx["is_head_mask"],
    )
    print(f"  MMR (C=500) done in {time.perf_counter() - t1:.2f}s")
    for lam in [1.0, 0.7, 0.5, 0.2, 0.0]:
        k = str(float(lam))
        m1, m5 = mmr_c100[k], mmr_c500[k]
        print(f"    lam={lam:.1f} | C100: Rec={m1['recall']:.4f}, ILD={m1['ild']:.4f}, Tail={m1['tail_share']:.4f} | "
              f"C500: Rec={m5['recall']:.4f}, ILD={m5['ild']:.4f}, Tail={m5['tail_share']:.4f}")
    return {"mmr_c100": mmr_c100, "mmr_c500": mmr_c500}


# ---------------------------------------------------------------------------
# Step 3b: Evaluate LightGCN + 3-Term Fair-MMR (Binary Tail 80/20, 15 rays)
# ---------------------------------------------------------------------------
def step3b_eval_fair_mmr_c100_and_c500(ctx: Dict) -> Dict:
    print("\n[Step 3b] Evaluating LightGCN + 3-Term Fair-MMR (Binary Tail 80/20, 15 simplex rays)...")
    device = ctx["device"]
    is_tail_mask_t = 1.0 - ctx["is_head_mask_t"]

    # Exact-reduction unit tests on 8 test users (C=100): p3=0 must match 2-term MMR identically
    bu = ctx["eval_ctx"].test_users[:8]
    bu_t = torch.tensor(bu, dtype=torch.long, device=device)
    with torch.no_grad():
        sc = torch.matmul(ctx["e_base_u"][bu_t], ctx["e_base_i"].T.contiguous())
        all_pos = ctx["loader"].get_user_pos_items(bu)
        ex_r, ex_c = [], []
        for row_i, items in enumerate(all_pos):
            if len(items) > 0:
                ex_r.extend([row_i] * len(items))
                ex_c.extend(items)
        if ex_r:
            sc[
                torch.tensor(ex_r, dtype=torch.long, device=device),
                torch.tensor(ex_c, dtype=torch.long, device=device),
            ] = -float("inf")
        tv, ti = torch.topk(sc, k=100, dim=1)
        s_min = tv.min(dim=1, keepdim=True).values
        s_max = tv.max(dim=1, keepdim=True).values
        rel = (tv - s_min) / (s_max - s_min + 1e-8)

        f_half = fair_mmr_greedy_batch(ti, rel, ctx["e_base_items_norm"], is_tail_mask_t, ray=(0.5, 0.5, 0.0), top_k=20)
        m_half = mmr_greedy_batch(ti, rel, ctx["e_base_items_norm"], lam=0.5, top_k=20)
        assert torch.equal(f_half, m_half), "Fair-MMR (0.5, 0.5, 0.0) did not match 2-term MMR(0.5)!"

        f_one = fair_mmr_greedy_batch(ti, rel, ctx["e_base_items_norm"], is_tail_mask_t, ray=(1.0, 0.0, 0.0), top_k=20)
        m_one = mmr_greedy_batch(ti, rel, ctx["e_base_items_norm"], lam=1.0, top_k=20)
        assert torch.equal(f_one, m_one), "Fair-MMR (1.0, 0.0, 0.0) did not match 2-term MMR(1.0)!"
    print("  Unit tests PASSED: Fair-MMR (0.5,0.5,0)==MMR(0.5) and (1,0,0)==MMR(1.0)")

    simplex_rays = _build_simplex_grid(steps=4)  # exact 15 rays matching 3-task PE-PHN
    t0 = time.perf_counter()
    fair_c100 = evaluate_fair_mmr_simplex(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], is_head_mask=ctx["is_head_mask"],
        cand_k=100, rays=simplex_rays, user_batch_size=250,
    )
    print(f"  Fair-MMR (C=100, 15 rays) done in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    fair_c500 = evaluate_fair_mmr_simplex(
        ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"], is_head_mask=ctx["is_head_mask"],
        cand_k=500, rays=simplex_rays, user_batch_size=100,
    )
    print(f"  Fair-MMR (C=500, 15 rays) done in {time.perf_counter() - t1:.2f}s")

    key_rays = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.25, 0.25, 0.5), (0.5, 0.25, 0.25)]
    for kr in key_rays:
        idx = simplex_rays.index(kr)
        r1, r5 = fair_c100[idx], fair_c500[idx]
        print(f"    ray={list(kr)} | C100: Rec={r1['recall']:.4f}, ILD={r1['ild']:.4f}, Tail={r1['tail_share']:.4f} | "
              f"C500: Rec={r5['recall']:.4f}, ILD={r5['ild']:.4f}, Tail={r5['tail_share']:.4f}")
    return {"fair_mmr_c100": fair_c100, "fair_mmr_c500": fair_c500}


# ---------------------------------------------------------------------------
# Step 4: Train & evaluate 3-Task PE-PHN (3 seeds × 25 ep, 15 simplex rays)
# ---------------------------------------------------------------------------
def _verify_pephn_3task_integrity(model: PE_PHN, graph: torch.Tensor, device: torch.device) -> float:
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == 41856, f"Expected 41,856 trainable params for n_tasks=3, got {n_params}"

    ray = torch.tensor([0.2, 0.3, 0.5], device=device)
    u0, i0 = model.predict(ray)
    assert (torch.cat([u0, i0], dim=0) - model.E_base).abs().max().item() == 0.0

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
    assert rel_err < 1e-5, f"Precompute equivalence failed: {rel_err:.3e}"
    return rel_err


def step4_train_and_eval_pephn_3task(
    ctx: Dict,
    seeds: List[int],
    epochs: int,
    lr: float,
    batch_size: int,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Dict:
    print(f"\n[Step 4] Training 3-Task PE-PHN ({len(seeds)} seeds × {epochs} epochs, lr={lr}, Dirichlet(1,1,1))...")
    device = ctx["device"]
    loader = ctx["loader"]
    eval_ctx = ctx["eval_ctx"]
    simplex_rays = _build_simplex_grid(steps=4)  # 15 rays

    pe_by_seed, interp_by_seed = [], []
    histories, grad_cals = [], []
    seed0_model = None
    equiv_rel_err = None

    for s_idx, seed in enumerate(seeds):
        print(f"\n  >>> Seed {seed} ({s_idx + 1}/{len(seeds)})")
        _set_seed(seed)
        model = PE_PHN(
            n_tasks=3, high_dim=64, pretrained_weights=ctx["e0"],
            rank=16, emb_path=str(CONVERGED_EMB_PATH),
        ).to(device)
        model.precompute_graph(ctx["graph"], n_layers=3)

        if s_idx == 0:
            equiv_rel_err = _verify_pephn_3task_integrity(model, ctx["graph"], device)
            print(f"  Verified PE_PHN(n_tasks=3): 41,856 params (+64 vs 2-task) | rel_err={equiv_rel_err:.3e}")

        init_triples = loader.sample_bpr_triples()
        gcal = measure_initial_grad_norms_3task(
            model, init_triples, ctx["cand_pool"], ctx["e_base_items_norm"], ctx["is_head_mask_t"],
            device=device, batch_size=batch_size, n_batches=5, c_sub=c_sub, tau=tau,
        )
        grad_cals.append(gcal)
        g_bpr, g_div, g_fair = gcal["g_bpr_0"], gcal["g_div_0"], gcal["g_fair_0"]
        print(f"  init grad norms: g_bpr={g_bpr:.3e}, g_div={g_div:.3e}, g_fair={g_fair:.3e}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        dirichlet = Dirichlet(torch.tensor([1.0, 1.0, 1.0], device=device))
        hist = {"epoch": [], "bpr_loss": [], "div_loss": [], "fair_loss": [], "sum_y_sq": [], "epoch_sec": []}

        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.perf_counter()
            triples = init_triples if ep == 1 else loader.sample_bpr_triples()
            triples = triples[np.random.permutation(len(triples))]
            u_all = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
            p_all = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
            n_all = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

            bpr_l = div_l = fair_l = ysq_l = 0.0
            nb = 0
            for start in range(0, len(u_all), batch_size):
                end = start + batch_size
                bu, bp, bn = u_all[start:end], p_all[start:end], n_all[start:end]
                ray = dirichlet.sample()
                u_emb, i_emb = model.predict(ray)

                l_bpr = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
                l_div, l_fair, sum_y_sq = zscore_div_and_fairness_losses(
                    u_emb, i_emb, ctx["e_base_items_norm"], ctx["is_head_mask_t"],
                    bu, ctx["cand_pool"], c_sub=c_sub, tau=tau,
                )
                total = ray[0] * (l_bpr / g_bpr) + ray[1] * (l_div / g_div) + ray[2] * (l_fair / g_fair)

                optimizer.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                bpr_l += float(l_bpr.detach().item())
                div_l += float(l_div.detach().item())
                fair_l += float(l_fair.detach().item())
                ysq_l += float(sum_y_sq.detach().item())
                nb += 1

            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_sec = time.perf_counter() - t0
            hist["epoch"].append(ep)
            hist["bpr_loss"].append(bpr_l / nb)
            hist["div_loss"].append(div_l / nb)
            hist["fair_loss"].append(fair_l / nb)
            hist["sum_y_sq"].append(ysq_l / nb)
            hist["epoch_sec"].append(ep_sec)

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"    ep {ep:2d}/{epochs} | bpr={bpr_l/nb:.4f} | div={div_l/nb:.4f} | "
                      f"fair={fair_l/nb:.4f} | sum_y2={ysq_l/nb:.4f} | {ep_sec:.2f}s")

        histories.append(hist)
        if s_idx == 0:
            seed0_model = model
            PEPHN_3TASK_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "MLP": model.MLP.state_dict(),
                "weight_generator": model.weight_generator.state_dict(),
                "n_tasks": 3, "seed": seed, "epochs": epochs, "trainable_params": 41856,
            }, str(PEPHN_3TASK_CKPT))
            print(f"  Saved 3-task checkpoint -> {PEPHN_3TASK_CKPT}")

        model.eval()
        s_pe, s_ln = [], []
        with torch.no_grad():
            for ray_t in simplex_rays:
                uf, itf = model.predict(torch.tensor(ray_t, dtype=torch.float32, device=device))
                s_pe.append(evaluate_embeddings(
                    uf, itf, loader, eval_ctx, ctx["e_base_items_norm"],
                    use_sigmoid=False, is_head_mask=ctx["is_head_mask"],
                ))
                ul, itl = predict_3corner_core_interp(model, ray_t)
                s_ln.append(evaluate_embeddings(
                    ul, itl, loader, eval_ctx, ctx["e_base_items_norm"],
                    use_sigmoid=False, is_head_mask=ctx["is_head_mask"],
                ))
        pe_by_seed.append(s_pe)
        interp_by_seed.append(s_ln)

    # Shuffle invariance test at fairness corner (0, 0, 1)
    fair_idx = simplex_rays.index((0.0, 0.0, 1.0))
    with torch.no_grad():
        uf_f, itf_f = seed0_model.predict(torch.tensor([0.0, 0.0, 1.0], device=device))
        shuf_diff = run_shuffle_invariance_test(
            uf_f, itf_f, loader, eval_ctx, ctx["e_base_items_norm"],
            ref_metrics=pe_by_seed[0][fair_idx], is_head_mask=ctx["is_head_mask"],
        )
    print(f"\n  Fairness corner (0,0,1) Shuffle test: max |diff| = {shuf_diff:.3e} (PASS)")

    pe_summary = _aggregate_simplex(pe_by_seed, simplex_rays)
    lin_summary = _aggregate_simplex(interp_by_seed, simplex_rays)

    print("\n  --- Key 3-Task Simplex Corners (3 seeds mean ± std) ---")
    for r in pe_summary:
        if max(r["ray"]) == 1.0 or r["ray"] == [0.25, 0.25, 0.5] or r["ray"] == [0.5, 0.25, 0.25]:
            print(f"    ray={r['ray']} | Rec={r['recall_mean']:.4f} | ILD={r['ild_mean']:.4f} | "
                  f"Tail={r['tail_share_mean']:.4f} | 1-Gini={r['one_minus_gini_mean']:.4f}")

    return {
        "seed0_model": seed0_model,
        "trainable_params": 41856,
        "equiv_rel_err": equiv_rel_err,
        "shuffle_max_diff": shuf_diff,
        "simplex_summary": pe_summary,
        "corner_interp_summary": lin_summary,
        "histories": histories,
        "grad_calibrations": grad_cals,
    }


# ---------------------------------------------------------------------------
# Step 4b: Train & evaluate 3-Task PE-PHN with Exact Pareto Optimal (EPO) LP
# ---------------------------------------------------------------------------
def _verify_epo_unit_tests(model: PE_PHN, ctx: Dict, batch_size: int, c_sub: int = 50, tau: float = 1.0):
    # 1. Synthetic LP sanity: balancing vs dominance
    G_id = np.eye(3, dtype=np.float64)
    a_bal, m_bal = solve_epo_alpha(np.array([3.0, 1.0, 1.0]), G_id, np.array([1.0 / 3.0] * 3))
    assert m_bal == "bal" and np.all(a_bal >= -1e-9) and abs(a_bal.sum() - 3.0) < 1e-5, (
        f"EPO bal unit test failed: {a_bal}, {m_bal}"
    )
    a_dom, m_dom = solve_epo_alpha(np.array([1.0, 1.0, 1.0]), G_id, np.array([1.0 / 3.0] * 3))
    assert m_dom in ("dom", "rel") and np.all(a_dom >= -1e-9) and abs(a_dom.sum() - 3.0) < 1e-5, (
        f"EPO dom unit test failed: {a_dom}, {m_dom}"
    )

    # 2. Gradient equivalence test on PE_PHN(n_tasks=3)
    device = ctx["device"]
    triples = ctx["loader"].sample_bpr_triples()[:batch_size]
    bu = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
    bp = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
    bn = torch.tensor(triples[:, 2], dtype=torch.long, device=device)
    ray = torch.tensor([0.2, 0.3, 0.5], device=device)

    model.train()
    model.zero_grad()
    u_emb, i_emb = model.predict(ray)
    l1 = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
    l2, l3, _ = zscore_div_and_fairness_losses(
        u_emb, i_emb, ctx["e_base_items_norm"], ctx["is_head_mask_t"],
        bu, ctx["cand_pool"], c_sub=c_sub, tau=tau,
    )
    # Use deterministic candidate slice by cloning normalized losses via fixed random seed
    torch.manual_seed(12345)
    model.zero_grad()
    u_emb, i_emb = model.predict(ray)
    l1 = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
    l2, l3, _ = zscore_div_and_fairness_losses(
        u_emb, i_emb, ctx["e_base_items_norm"], ctx["is_head_mask_t"],
        bu, ctx["cand_pool"], c_sub=c_sub, tau=tau,
    )
    losses_list = [l1, torch.clamp(l2, min=1e-6), l3]
    alpha_s, mode = epo_backward_step(model, losses_list, ray)
    params = [p for p in model.parameters() if p.requires_grad]
    g_epo = torch.cat([p.grad.detach().reshape(-1) for p in params]).clone()

    torch.manual_seed(12345)
    model.zero_grad()
    u_emb, i_emb = model.predict(ray)
    l1r = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
    l2r, l3r, _ = zscore_div_and_fairness_losses(
        u_emb, i_emb, ctx["e_base_items_norm"], ctx["is_head_mask_t"],
        bu, ctx["cand_pool"], c_sub=c_sub, tau=tau,
    )
    alpha_t = torch.tensor(alpha_s, dtype=l1r.dtype, device=device)
    total_ref = alpha_t[0] * l1r + alpha_t[1] * torch.clamp(l2r, min=1e-6) + alpha_t[2] * l3r
    total_ref.backward()
    g_ref = torch.cat([p.grad.detach().reshape(-1) for p in params]).clone()
    model.zero_grad()

    rel_err = float((g_epo - g_ref).norm().item() / (g_ref.norm().item() + 1e-12))
    assert rel_err < 1e-5, f"EPO grad equivalence failed: rel_err={rel_err:.3e}"
    print(f"  EPO unit tests PASSED: LP(bal={m_bal}, dom={m_dom}) | grad_equiv rel_err={rel_err:.3e} (mode={mode})")


def step4b_train_and_eval_pephn_3task_epo(
    ctx: Dict,
    seeds: List[int],
    epochs: int,
    lr: float,
    batch_size: int,
    c_sub: int = 50,
    tau: float = 1.0,
) -> Dict:
    print(f"\n[Step 4b] Training 3-Task PE-PHN with EPO Solver ({len(seeds)} seeds × {epochs} epochs, lr={lr}, Dirichlet(1,1,1))...")
    device = ctx["device"]
    loader = ctx["loader"]
    eval_ctx = ctx["eval_ctx"]
    simplex_rays = _build_simplex_grid(steps=4)  # exact 15 rays

    pe_by_seed, interp_by_seed = [], []
    histories = []
    seed0_model = None

    for s_idx, seed in enumerate(seeds):
        print(f"\n  >>> [EPO] Seed {seed} ({s_idx + 1}/{len(seeds)})")
        _set_seed(seed)
        model = PE_PHN(
            n_tasks=3, high_dim=64, pretrained_weights=ctx["e0"],
            rank=16, emb_path=str(CONVERGED_EMB_PATH),
        ).to(device)
        model.precompute_graph(ctx["graph"], n_layers=3)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params == 41856, f"Expected 41,856 trainable params for n_tasks=3, got {n_params}"

        if s_idx == 0:
            _verify_epo_unit_tests(model, ctx, batch_size=batch_size, c_sub=c_sub, tau=tau)
            _set_seed(seed)  # reset RNG so initial triples match LS seed 0 cleanly

        init_triples = loader.sample_bpr_triples()
        gcal = measure_initial_grad_norms_3task(
            model, init_triples, ctx["cand_pool"], ctx["e_base_items_norm"], ctx["is_head_mask_t"],
            device=device, batch_size=batch_size, n_batches=5, c_sub=c_sub, tau=tau,
        )
        i_bpr = max(gcal["init_bpr_val"], 1e-8)
        i_div = max(gcal["init_div_val"], 1e-8)
        i_fair = max(gcal["init_fair_val"], 1e-8)
        print(f"  init loss scales: bpr={i_bpr:.5f}, div={i_div:.5f}, fair={i_fair:.5f}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        dirichlet = Dirichlet(torch.tensor([1.0, 1.0, 1.0], device=device))
        hist = {
            "epoch": [], "bpr_loss": [], "div_loss": [], "fair_loss": [],
            "sum_y_sq": [], "bal_pct": [], "dom_pct": [], "rel_pct": [], "fallback_pct": [],
            "epoch_sec": [],
        }

        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.perf_counter()
            triples = init_triples if ep == 1 else loader.sample_bpr_triples()
            triples = triples[np.random.permutation(len(triples))]
            u_all = torch.tensor(triples[:, 0], dtype=torch.long, device=device)
            p_all = torch.tensor(triples[:, 1], dtype=torch.long, device=device)
            n_all = torch.tensor(triples[:, 2], dtype=torch.long, device=device)

            bpr_l = div_l = fair_l = ysq_l = 0.0
            mode_counts = {"bal": 0, "dom": 0, "rel": 0, "fallback": 0}
            nb = 0
            for start in range(0, len(u_all), batch_size):
                end = start + batch_size
                bu, bp, bn = u_all[start:end], p_all[start:end], n_all[start:end]
                ray = dirichlet.sample()
                u_emb, i_emb = model.predict(ray)

                l_bpr = bpr_loss_fn(u_emb, i_emb, bu, bp, bn)
                l_div, l_fair, sum_y_sq = zscore_div_and_fairness_losses(
                    u_emb, i_emb, ctx["e_base_items_norm"], ctx["is_head_mask_t"],
                    bu, ctx["cand_pool"], c_sub=c_sub, tau=tau,
                )
                norm_losses = [
                    l_bpr / i_bpr,
                    torch.clamp(l_div, min=1e-6) / i_div,
                    l_fair / i_fair,
                ]

                optimizer.zero_grad()
                _, mode = epo_backward_step(model, norm_losses, ray, eps=1e-4)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                mode_counts[mode] += 1
                bpr_l += float(l_bpr.detach().item())
                div_l += float(l_div.detach().item())
                fair_l += float(l_fair.detach().item())
                ysq_l += float(sum_y_sq.detach().item())
                nb += 1

            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_sec = time.perf_counter() - t0
            hist["epoch"].append(ep)
            hist["bpr_loss"].append(bpr_l / nb)
            hist["div_loss"].append(div_l / nb)
            hist["fair_loss"].append(fair_l / nb)
            hist["sum_y_sq"].append(ysq_l / nb)
            hist["bal_pct"].append(100.0 * mode_counts["bal"] / nb)
            hist["dom_pct"].append(100.0 * mode_counts["dom"] / nb)
            hist["rel_pct"].append(100.0 * mode_counts["rel"] / nb)
            hist["fallback_pct"].append(100.0 * mode_counts["fallback"] / nb)
            hist["epoch_sec"].append(ep_sec)

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(
                    f"    ep {ep:2d}/{epochs} | bpr={bpr_l/nb:.4f} | div={div_l/nb:.4f} | "
                    f"fair={fair_l/nb:.4f} | sum_y2={ysq_l/nb:.4f} | "
                    f"bal={hist['bal_pct'][-1]:.1f}% dom={hist['dom_pct'][-1]:.1f}% "
                    f"fb={hist['fallback_pct'][-1]:.1f}% | {ep_sec:.2f}s"
                )

        histories.append(hist)
        if s_idx == 0:
            seed0_model = model
            PEPHN_3TASK_EPO_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "MLP": model.MLP.state_dict(),
                "weight_generator": model.weight_generator.state_dict(),
                "n_tasks": 3, "solver": "EPO", "seed": seed, "epochs": epochs, "trainable_params": 41856,
            }, str(PEPHN_3TASK_EPO_CKPT))
            print(f"  Saved 3-task EPO checkpoint -> {PEPHN_3TASK_EPO_CKPT}")

        model.eval()
        s_pe, s_ln = [], []
        with torch.no_grad():
            for ray_t in simplex_rays:
                uf, itf = model.predict(torch.tensor(ray_t, dtype=torch.float32, device=device))
                s_pe.append(evaluate_embeddings(
                    uf, itf, loader, eval_ctx, ctx["e_base_items_norm"],
                    use_sigmoid=False, is_head_mask=ctx["is_head_mask"],
                ))
                ul, itl = predict_3corner_core_interp(model, ray_t)
                s_ln.append(evaluate_embeddings(
                    ul, itl, loader, eval_ctx, ctx["e_base_items_norm"],
                    use_sigmoid=False, is_head_mask=ctx["is_head_mask"],
                ))
        pe_by_seed.append(s_pe)
        interp_by_seed.append(s_ln)

    fair_idx = simplex_rays.index((0.0, 0.0, 1.0))
    with torch.no_grad():
        uf_f, itf_f = seed0_model.predict(torch.tensor([0.0, 0.0, 1.0], device=device))
        shuf_diff = run_shuffle_invariance_test(
            uf_f, itf_f, loader, eval_ctx, ctx["e_base_items_norm"],
            ref_metrics=pe_by_seed[0][fair_idx], is_head_mask=ctx["is_head_mask"],
        )
    print(f"\n  [EPO] Fairness corner (0,0,1) Shuffle test: max |diff| = {shuf_diff:.3e} (PASS)")

    pe_summary = _aggregate_simplex(pe_by_seed, simplex_rays)
    lin_summary = _aggregate_simplex(interp_by_seed, simplex_rays)

    print("\n  --- Key 3-Task EPO Simplex Corners (3 seeds mean) ---")
    for r in pe_summary:
        if max(r["ray"]) == 1.0 or r["ray"] == [0.25, 0.25, 0.5] or r["ray"] == [0.5, 0.25, 0.25]:
            print(f"    ray={r['ray']} | Rec={r['recall_mean']:.4f} | ILD={r['ild_mean']:.4f} | "
                  f"Tail={r['tail_share_mean']:.4f} | 1-Gini={r['one_minus_gini_mean']:.4f}")

    return {
        "seed0_model": seed0_model,
        "shuffle_max_diff": shuf_diff,
        "simplex_summary": pe_summary,
        "corner_interp_summary": lin_summary,
        "histories": histories,
    }


# ---------------------------------------------------------------------------
# Step 5: 3D Hybrid (4 Fairness anchor rays × 5 MMR lambdas) at C=100 & C=500
# ---------------------------------------------------------------------------
def step5_eval_3d_hybrid_c100_and_c500(ctx: Dict, model: PE_PHN) -> Dict:
    print("\n[Step 5] Evaluating 3D Hybrid (4 Fairness anchors × 5 MMR lambdas) at C=100 and C=500...")
    hyb_c100, hyb_c500 = [], []
    t0 = time.perf_counter()
    for anchor in HYBRID_ANCHORS:
        with torch.no_grad():
            uh, ih = model.predict(torch.tensor(anchor, dtype=torch.float32, device=ctx["device"]))
        r100 = evaluate_mmr_sweep(
            uh, ih, ctx["e_base_items_norm"], ctx["loader"], ctx["eval_ctx"],
            cand_k=100, lambdas=HYBRID_LAMBDAS, user_batch_size=250, is_head_mask=ctx["is_head_mask"],
        )
        r500 = evaluate_mmr_sweep(
            uh, ih, ctx["e_base_items_norm"], ctx["loader"], ctx["eval_ctx"],
            cand_k=500, lambdas=HYBRID_LAMBDAS, user_batch_size=100, is_head_mask=ctx["is_head_mask"],
        )
        for lam in HYBRID_LAMBDAS:
            k = str(float(lam))
            p1 = dict(r100[k]); p1["anchor_ray"] = list(anchor); p1["mmr_lambda"] = lam
            p5 = dict(r500[k]); p5["anchor_ray"] = list(anchor); p5["mmr_lambda"] = lam
            hyb_c100.append(p1)
            hyb_c500.append(p5)
        print(f"  anchor={anchor} | C100 maxTail={max(r100[str(float(l))]['tail_share'] for l in HYBRID_LAMBDAS):.4f} | "
              f"C500 maxTail={max(r500[str(float(l))]['tail_share'] for l in HYBRID_LAMBDAS):.4f}")
    print(f"  3D Hybrid done in {time.perf_counter() - t0:.2f}s (20 points each for C=100 & C=500)")
    return {"hybrid_c100": hyb_c100, "hybrid_c500": hyb_c500}


# ---------------------------------------------------------------------------
# Step 6: Exact 3D Hypervolume (Recall@20 × ILD@20 × Tail-Share@20)
# ---------------------------------------------------------------------------
def step6_compute_3d_hypervolumes(
    pe_summary: List[Dict],
    interp_summary: List[Dict],
    mmr_c100: Dict,
    mmr_c500: Dict,
    fair_mmr_c100: List[Dict],
    fair_mmr_c500: List[Dict],
    hyb_c100: List[Dict],
    hyb_c500: List[Dict],
    pe_epo_summary: List[Dict] = None,
    interp_epo_summary: List[Dict] = None,
) -> Dict:
    print("\n[Step 6] Computing exact 3D Hypervolume (Recall × ILD × Tail-Share)...")
    # Sanity unit test: union of [0,2]x[0,1]x[0,1] and [0,1]x[0,2]x[0,2] == 5.0
    test_hv, test_nd = compute_hypervolume_3d([(2.0, 1.0, 1.0), (1.0, 2.0, 2.0)], (0.0, 0.0, 0.0))
    assert abs(test_hv - 5.0) < 1e-12 and test_nd == 2, f"3D HV unit test failed: {test_hv}, {test_nd}"

    pts = {
        "pephn_3task": [(r["recall_mean"], r["ild_mean"], r["tail_share_mean"]) for r in pe_summary],
        "corner_interp": [(r["recall_mean"], r["ild_mean"], r["tail_share_mean"]) for r in interp_summary],
    }
    if pe_epo_summary is not None:
        pts["pephn_3task_epo"] = [(r["recall_mean"], r["ild_mean"], r["tail_share_mean"]) for r in pe_epo_summary]
    if interp_epo_summary is not None:
        pts["corner_interp_epo"] = [(r["recall_mean"], r["ild_mean"], r["tail_share_mean"]) for r in interp_epo_summary]
    pts.update({
        "mmr_c100": [(m["recall"], m["ild"], m["tail_share"]) for m in mmr_c100.values()],
        "mmr_c500": [(m["recall"], m["ild"], m["tail_share"]) for m in mmr_c500.values()],
        "fair_mmr_c100": [(m["recall"], m["ild"], m["tail_share"]) for m in fair_mmr_c100],
        "fair_mmr_c500": [(m["recall"], m["ild"], m["tail_share"]) for m in fair_mmr_c500],
        "hybrid_c100": [(p["recall"], p["ild"], p["tail_share"]) for p in hyb_c100],
        "hybrid_c500": [(p["recall"], p["ild"], p["tail_share"]) for p in hyb_c500],
    })
    ref1 = (0.0, 0.0, 0.0)
    ref2 = (0.05, 0.30, 0.10)
    recall_floors = [0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.16]
    ild_floor, tail_floor = 0.30, 0.10
    total_counts = {k: len(v) for k, v in pts.items()}
    sweep_by_tau = {}
    for tau in recall_floors:
        ref_t = (tau, ild_floor, tail_floor)
        sweep_by_tau[f"{tau:.2f}"] = {
            "ref": list(ref_t),
            "hv": {k: compute_hypervolume_3d(v, ref_t)[0] for k, v in pts.items()},
            "valid_counts": {
                k: int(sum(1 for p in v if p[0] >= tau and p[1] >= ild_floor and p[2] >= tail_floor))
                for k, v in pts.items()
            },
            "total_counts": total_counts,
        }

    hv = {
        "ref1": list(ref1),
        "ref2": list(ref2),
        "ref1_hv": {k: compute_hypervolume_3d(v, ref1)[0] for k, v in pts.items()},
        "ref2_hv": {k: compute_hypervolume_3d(v, ref2)[0] for k, v in pts.items()},
        "practical_recall_sweep": {
            "recall_floors": recall_floors,
            "ild_floor": ild_floor,
            "tail_floor": tail_floor,
            "by_tau": sweep_by_tau,
        },
    }
    for label, key in [("Ref1 (0.0, 0.0, 0.0)   ", "ref1_hv"), ("Ref2 (0.05, 0.30, 0.10)", "ref2_hv")]:
        ref_f = max(hv[key]["fair_mmr_c500"], 1e-12)
        summary_str = ", ".join(f"{k}={v:.5f} ({100.0*v/ref_f:.1f}%)" for k, v in hv[key].items())
        print(f"  {label} [% vs Fair-MMR C=500]: {summary_str}")
    for tau_s in ["0.10", "0.12", "0.15"]:
        entry = sweep_by_tau[tau_s]
        ref_f5 = max(entry["hv"]["fair_mmr_c500"], 1e-12)
        summary_str = ", ".join(
            f"{k}={v:.6f} ({100.0*v/ref_f5:.1f}%, {entry['valid_counts'][k]}/{total_counts[k]})"
            for k, v in entry["hv"].items()
        )
        print(f"  Practical Ref ({tau_s}, 0.30, 0.10) [% vs FM-500]: {summary_str}")
    return hv


# ---------------------------------------------------------------------------
# Step 7: GPU-only Serving Latency (PE-PHN fixed/dyn, Hybrid, MMR, Fair-MMR)
# ---------------------------------------------------------------------------
def step7_benchmark_gpu_serving_latency(ctx: Dict, model: PE_PHN) -> Dict:
    print("\n[Step 7] Benchmarking GPU-only Serving Latency (batch_size = 1, 8, 32, 128, 500)...")
    is_tail_mask_t = 1.0 - ctx["is_head_mask_t"]
    lat = benchmark_gpu_serving_latency_3way(
        model, ctx["e_base_u"], ctx["e_base_i"], ctx["e_base_items_norm"],
        ctx["loader"], ctx["eval_ctx"].test_users, device=ctx["device"],
        batch_sizes=[1, 8, 32, 128, 500],
        is_tail_mask_t=is_tail_mask_t,
    )
    pu = lat["per_user_batch1"]
    print(f"  1-time ray adapt (GPU): {lat['pephn_adapt_gpu_ms']:.2f} ms")
    print(f"  batch=1 mean/p95: PE-PHN fixed={pu['pephn_fixed']['mean_ms']:.3f}/{pu['pephn_fixed']['p95_ms']:.3f} | "
          f"PE-PHN dyn={pu['pephn_dynamic']['mean_ms']:.3f}/{pu['pephn_dynamic']['p95_ms']:.3f} | "
          f"MMR C=100={pu['mmr_c100']['mean_ms']:.3f}/{pu['mmr_c100']['p95_ms']:.3f} | "
          f"MMR C=500={pu['mmr_c500']['mean_ms']:.3f}/{pu['mmr_c500']['p95_ms']:.3f} | "
          f"Fair-MMR C=100={pu['fair_mmr_c100']['mean_ms']:.3f}/{pu['fair_mmr_c100']['p95_ms']:.3f} | "
          f"Fair-MMR C=500={pu['fair_mmr_c500']['mean_ms']:.3f}/{pu['fair_mmr_c500']['p95_ms']:.3f}")
    return lat


# ---------------------------------------------------------------------------
# Step 8: Save JSON report & render 3 publication-grade 300-DPI plots (06..08)
# ---------------------------------------------------------------------------
def step8_save_report_and_plots(report: Dict, report_path: Path, plot_dir: Path):
    print("\n[Step 8] Saving JSON report & generating plots 06, 07, 08, 09, 10...")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    generate_exp03_plots(report, plot_dir)
    print(f"  Saved report -> {report_path}")
    print(
        "  Saved plots  -> 06_exp03_simplex_heatmaps.png, 07_exp03_3d_pareto_and_hypervolume.png, "
        "08_exp03_gpu_serving_latency.png, 09_exp03_practical_recall_constrained_hv.png, "
        "10_exp03_ls_vs_epo_ablation.png"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="EXP03: 3-Task Multi-Stakeholder PE-PHN (BPR + Div + 80/20 Fairness)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2020, 2021, 2022])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument(
        "--reuse_existing",
        action="store_true",
        help="Reuse verified 3-seed PE-PHN/MMR/Hybrid results from JSON & checkpoint; only run Fair-MMR + HV + latency + plots.",
    )
    parser.add_argument(
        "--recompute_hv_and_plots",
        action="store_true",
        help="Fast path: load saved JSON point clouds, recompute 3D & practical Recall-constrained HV, and regenerate plots 06..09.",
    )
    return parser.parse_args()


def _load_existing_exp03(ctx: Dict) -> Dict:
    print(f"\n[Reuse Mode] Loading verified 3-seed results from {REPORT_PATH} and {PEPHN_3TASK_CKPT}...")
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        prev = json.load(f)

    device = ctx["device"]
    seed0_model = PE_PHN(
        n_tasks=3, high_dim=64, pretrained_weights=ctx["e0"],
        rank=16, emb_path=str(CONVERGED_EMB_PATH),
    ).to(device)
    seed0_model.precompute_graph(ctx["graph"], n_layers=3)
    ckpt = torch.load(str(PEPHN_3TASK_CKPT), map_location=device, weights_only=True)
    seed0_model.MLP.load_state_dict(ckpt["MLP"])
    seed0_model.weight_generator.load_state_dict(ckpt["weight_generator"])
    n_params = sum(p.numel() for p in seed0_model.parameters() if p.requires_grad)
    assert n_params == 41856, f"Expected 41,856 trainable params for n_tasks=3, got {n_params}"
    seed0_model.eval()
    print(f"  Loaded PE_PHN(n_tasks=3) checkpoint ({n_params:,} params) & 3-seed metrics successfully.")

    out = {
        "base_raw": prev["base_lightgcn_raw"],
        "mmr": {"mmr_c100": prev["mmr_c100"], "mmr_c500": prev["mmr_c500"]},
        "fair_mmr": (
            {"fair_mmr_c100": prev["fair_mmr_c100"], "fair_mmr_c500": prev["fair_mmr_c500"]}
            if ("fair_mmr_c100" in prev and "fair_mmr_c500" in prev)
            else None
        ),
        "pe": {
            "seed0_model": seed0_model,
            "trainable_params": prev["trainable_params"],
            "equiv_rel_err": prev["precompute_equiv_rel_err"],
            "shuffle_max_diff": prev["shuffle_invariance_max_diff"],
            "simplex_summary": prev["pephn_3task_summary"],
            "corner_interp_summary": prev["corner_interp_summary"],
            "histories": prev["training_histories"],
            "grad_calibrations": prev["grad_calibrations"],
        },
        "hyb": {"hybrid_c100": prev["hybrid_c100"], "hybrid_c500": prev["hybrid_c500"]},
        "lat": (
            prev["serving_latency_gpu"]
            if (
                "serving_latency_gpu" in prev
                and "fair_mmr_c500" in prev["serving_latency_gpu"].get("per_user_batch1", {})
            )
            else None
        ),
        "config": prev.get("config"),
    }
    return out


def main():
    args = parse_args()
    if args.recompute_hv_and_plots and REPORT_PATH.exists():
        print(f"=== EXP03: Fast HV & Plot Recomputation from {REPORT_PATH.name} ===")
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)
        if "fair_mmr_c100" not in report or "fair_mmr_c500" not in report:
            raise RuntimeError("Saved report is missing fair_mmr_c100 / fair_mmr_c500; run with --reuse_existing first.")
        report["hypervolume_3d"] = step6_compute_3d_hypervolumes(
            report["pephn_3task_summary"], report["corner_interp_summary"],
            report["mmr_c100"], report["mmr_c500"],
            report["fair_mmr_c100"], report["fair_mmr_c500"],
            report["hybrid_c100"], report["hybrid_c500"],
            pe_epo_summary=report.get("pephn_3task_epo_summary"),
            interp_epo_summary=report.get("corner_interp_epo_summary"),
        )
        step8_save_report_and_plots(report, REPORT_PATH, PLOT_DIR)
        print("\n=== EXP03 HV & PLOTS RECOMPUTED SUCCESSFULLY ===")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== EXP03: 3-Task PE-PHN (Accuracy + Diversity + 80/20 Fairness) [{device_name}] ===")

    ctx = step1_load_data_backbone_and_groups(device)

    if args.reuse_existing and REPORT_PATH.exists() and PEPHN_3TASK_CKPT.exists():
        reused = _load_existing_exp03(ctx)
        base_raw = reused["base_raw"]
        mmr = reused["mmr"]
        fair_mmr = reused["fair_mmr"]
        pe = reused["pe"]
        hyb = reused["hyb"]
        lat = reused["lat"]
        cfg = reused["config"] or {
            "seeds": args.seeds, "epochs": args.epochs, "lr": args.lr,
            "batch_size": args.batch_size, "rank": 16, "high_dim": 64,
            "c_pool": 200, "c_sub": 50, "tau": 1.0,
        }
    else:
        if args.reuse_existing:
            print("  [WARN] --reuse_existing requested but JSON/checkpoint missing; running full pipeline.")
        base_raw = step2_eval_base_lightgcn(ctx)
        mmr = step3_eval_mmr_c100_and_c500(ctx)
        fair_mmr = None
        pe = step4_train_and_eval_pephn_3task(ctx, args.seeds, args.epochs, args.lr, args.batch_size)
        hyb = step5_eval_3d_hybrid_c100_and_c500(ctx, pe["seed0_model"])
        lat = None
        cfg = {
            "seeds": args.seeds, "epochs": args.epochs, "lr": args.lr,
            "batch_size": args.batch_size, "rank": 16, "high_dim": 64,
            "c_pool": 200, "c_sub": 50, "tau": 1.0,
        }

    if fair_mmr is None:
        fair_mmr = step3b_eval_fair_mmr_c100_and_c500(ctx)
    else:
        print("\n[Reuse Mode] Reusing verified Fair-MMR (C=100 & C=500) 15-ray results.")

    pe_epo = step4b_train_and_eval_pephn_3task_epo(
        ctx, cfg["seeds"], cfg["epochs"], cfg["lr"], cfg["batch_size"],
        c_sub=cfg.get("c_sub", 50), tau=cfg.get("tau", 1.0),
    )

    hv = step6_compute_3d_hypervolumes(
        pe["simplex_summary"], pe["corner_interp_summary"],
        mmr["mmr_c100"], mmr["mmr_c500"],
        fair_mmr["fair_mmr_c100"], fair_mmr["fair_mmr_c500"],
        hyb["hybrid_c100"], hyb["hybrid_c500"],
        pe_epo_summary=pe_epo["simplex_summary"],
        interp_epo_summary=pe_epo["corner_interp_summary"],
    )

    if lat is None:
        lat = step7_benchmark_gpu_serving_latency(ctx, pe["seed0_model"])
    else:
        print("\n[Reuse Mode] Reusing verified GPU serving latency results (incl. Fair-MMR).")

    report = {
        "experiment": "exp03_three_task_fairness",
        "device_name": device_name,
        "dataset": "gowalla",
        "trainable_params": pe["trainable_params"],
        "precompute_equiv_rel_err": pe["equiv_rel_err"],
        "shuffle_invariance_max_diff": pe["shuffle_max_diff"],
        "epo_shuffle_invariance_max_diff": pe_epo["shuffle_max_diff"],
        "group_stats_80_20": ctx["group_stats"],
        "config": cfg,
        "base_lightgcn_raw": base_raw,
        "mmr_c100": mmr["mmr_c100"],
        "mmr_c500": mmr["mmr_c500"],
        "fair_mmr_c100": fair_mmr["fair_mmr_c100"],
        "fair_mmr_c500": fair_mmr["fair_mmr_c500"],
        "pephn_3task_summary": pe["simplex_summary"],
        "corner_interp_summary": pe["corner_interp_summary"],
        "pephn_3task_epo_summary": pe_epo["simplex_summary"],
        "corner_interp_epo_summary": pe_epo["corner_interp_summary"],
        "hybrid_c100": hyb["hybrid_c100"],
        "hybrid_c500": hyb["hybrid_c500"],
        "training_histories": pe["histories"],
        "epo_training_histories": pe_epo["histories"],
        "grad_calibrations": pe["grad_calibrations"],
        "hypervolume_3d": hv,
        "serving_latency_gpu": lat,
    }
    step8_save_report_and_plots(report, REPORT_PATH, PLOT_DIR)
    print("\n=== EXP03 COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
