"""Serving latency benchmark (per-user batch=1 with p50/p95/p99 + per-batch sweep, GPU & CPU)."""

import copy
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from .mmr import fair_mmr_greedy_batch, mmr_greedy_batch


def _stats_ms(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def _mask_batch_scores(scores: torch.Tensor, bu: List[int], loader):
    all_pos = loader.get_user_pos_items(bu)
    ex_r, ex_c = [], []
    for row_i, items in enumerate(all_pos):
        if len(items) > 0:
            ex_r.extend([row_i] * len(items))
            ex_c.extend(items)
    if ex_r:
        scores[
            torch.tensor(ex_r, dtype=torch.long, device=scores.device),
            torch.tensor(ex_c, dtype=torch.long, device=scores.device),
        ] = -float("inf")


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _bench_device_serving(
    u_pe: torch.Tensor,
    i_pe: torch.Tensor,
    u_base: torch.Tensor,
    i_base: torch.Tensor,
    e_norm: torch.Tensor,
    loader,
    test_users: List[int],
    device: torch.device,
    batch_sizes: List[int],
    n_stream: int,
    n_batch_users: int,
    top_k: int = 20,
) -> Dict:
    i_pe_t = i_pe.T.contiguous()
    i_base_t = i_base.T.contiguous()

    # Warm-up
    w_bu = test_users[: min(8, len(test_users))]
    w_t = torch.tensor(w_bu, dtype=torch.long, device=device)
    _sc = torch.matmul(u_pe[w_t], i_pe_t)
    _ = torch.topk(_sc, k=top_k, dim=1)
    _tv, _ti = torch.topk(torch.matmul(u_base[w_t], i_base_t), k=100, dim=1)
    _rel = (_tv - _tv.min(1, keepdim=True).values) / (_tv.max(1, keepdim=True).values - _tv.min(1, keepdim=True).values + 1e-8)
    _ = mmr_greedy_batch(_ti, _rel, e_norm, lam=0.5, top_k=top_k)
    _sync(device)

    # 1. Per-user online streaming (batch_size = 1) with full percentile distribution
    stream_users = test_users[:n_stream]
    pe_samples = []
    for uid in stream_users:
        _sync(device)
        t0 = time.perf_counter()
        sc = torch.matmul(u_pe[uid : uid + 1], i_pe_t)
        _mask_batch_scores(sc, [uid], loader)
        _ = torch.topk(sc, k=top_k, dim=1)
        _sync(device)
        pe_samples.append((time.perf_counter() - t0) * 1000.0)

    mmr_stream = {}
    for cand_k in [100, 500]:
        ms_list = []
        for uid in stream_users:
            _sync(device)
            t0 = time.perf_counter()
            sc = torch.matmul(u_base[uid : uid + 1], i_base_t)
            _mask_batch_scores(sc, [uid], loader)
            tv, ti = torch.topk(sc, k=cand_k, dim=1)
            rel = (tv - tv.min(1, keepdim=True).values) / (tv.max(1, keepdim=True).values - tv.min(1, keepdim=True).values + 1e-8)
            _ = mmr_greedy_batch(ti, rel, e_norm, lam=0.5, top_k=top_k)
            _sync(device)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        mmr_stream[f"c{cand_k}"] = _stats_ms(ms_list)

    # 2. Per-batch sweep (amortized ms/user across batch_size)
    batch_sweep = {}
    for bs in batch_sizes:
        if bs == 1:
            batch_sweep["1"] = {
                "pephn_ms_per_user": float(np.mean(pe_samples)),
                "mmr_c100_ms_per_user": float(mmr_stream["c100"]["mean_ms"]),
                "mmr_c500_ms_per_user": float(mmr_stream["c500"]["mean_ms"]),
                "n_users": n_stream,
            }
            continue

        # Ensure an exact multiple of bs (up to n_batch_users)
        n_eval = max(bs, (n_batch_users // bs) * bs)
        n_eval = min(n_eval, len(test_users))
        eval_users = test_users[:n_eval]

        # PE-PHN batched
        _sync(device)
        t0 = time.perf_counter()
        for start in range(0, n_eval, bs):
            bu = eval_users[start : start + bs]
            bu_t = torch.tensor(bu, dtype=torch.long, device=device)
            sc = torch.matmul(u_pe[bu_t], i_pe_t)
            _mask_batch_scores(sc, bu, loader)
            _ = torch.topk(sc, k=top_k, dim=1)
        _sync(device)
        pe_ms_u = (time.perf_counter() - t0) * 1000.0 / float(n_eval)

        # MMR C=100 & C=500 batched (cap GPU C=500 bs=500 chunking cleanly via sub-batches if needed)
        mmr_ms = {}
        for cand_k in [100, 500]:
            _sync(device)
            t0 = time.perf_counter()
            t_retr = 0.0
            t_rerank = 0.0
            # Keep memory safe on 6GB RTX 3050 for C=500: process max 128 per bmm
            sub_bs = min(bs, 128) if (cand_k == 500 and device.type == "cuda") else bs
            for start in range(0, n_eval, sub_bs):
                bu = eval_users[start : min(start + sub_bs, n_eval)]
                bu_t = torch.tensor(bu, dtype=torch.long, device=device)
                tr0 = time.perf_counter()
                sc = torch.matmul(u_base[bu_t], i_base_t)
                _mask_batch_scores(sc, bu, loader)
                tv, ti = torch.topk(sc, k=cand_k, dim=1)
                _sync(device)
                t_retr += time.perf_counter() - tr0

                tr1 = time.perf_counter()
                rel = (tv - tv.min(1, keepdim=True).values) / (tv.max(1, keepdim=True).values - tv.min(1, keepdim=True).values + 1e-8)
                _ = mmr_greedy_batch(ti, rel, e_norm, lam=0.5, top_k=top_k)
                _sync(device)
                t_rerank += time.perf_counter() - tr1
            mmr_ms[f"c{cand_k}"] = {
                "total": float((t_retr + t_rerank) * 1000.0 / float(n_eval)),
                "retrieval": float(t_retr * 1000.0 / float(n_eval)),
                "rerank": float(t_rerank * 1000.0 / float(n_eval)),
            }

        batch_sweep[str(bs)] = {
            "pephn_ms_per_user": float(pe_ms_u),
            "mmr_c100_ms_per_user": mmr_ms["c100"]["total"],
            "mmr_c100_retrieval_ms": mmr_ms["c100"]["retrieval"],
            "mmr_c100_rerank_ms": mmr_ms["c100"]["rerank"],
            "mmr_c500_ms_per_user": mmr_ms["c500"]["total"],
            "mmr_c500_retrieval_ms": mmr_ms["c500"]["retrieval"],
            "mmr_c500_rerank_ms": mmr_ms["c500"]["rerank"],
            "n_users": n_eval,
        }

    return {
        "per_user_batch1": {
            "n_requests": n_stream,
            "pephn": _stats_ms(pe_samples),
            "mmr_c100": mmr_stream["c100"],
            "mmr_c500": mmr_stream["c500"],
        },
        "batch_sweep": batch_sweep,
    }


@torch.no_grad()
def benchmark_serving_latency(
    model,
    e_base_u: torch.Tensor,
    e_base_i: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    loader,
    test_users: List[int],
    device: torch.device,
    batch_sizes: List[int] = (1, 8, 32, 128, 500),
) -> Dict:
    """Measure PE-PHN vs MMR serving latency (per-user batch=1 + batch sweep) on GPU & CPU."""
    model.eval()
    ray = torch.tensor([0.5, 0.5], device=device)

    # 1. Measure 1-time global ray adaptation cost on GPU (and CPU)
    for _ in range(10):
        u_pe, i_pe = model.predict(ray)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(30):
        u_pe, i_pe = model.predict(ray)
    _sync(device)
    adapt_gpu_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    # GPU benchmark
    gpu_res = _bench_device_serving(
        u_pe, i_pe, e_base_u, e_base_i, e_base_items_norm,
        loader, test_users, device=device, batch_sizes=list(batch_sizes),
        n_stream=200, n_batch_users=2000, top_k=20,
    )

    # Full-catalog GPU pass (all 29,858 users, bs=500 for PE-PHN & MMR C=100)
    n_full = len(test_users)
    i_pe_t = i_pe.T.contiguous()
    _sync(device)
    t0 = time.perf_counter()
    u_pe, i_pe = model.predict(ray)
    i_pe_t = i_pe.T.contiguous()
    for start in range(0, n_full, 500):
        bu = test_users[start : min(start + 500, n_full)]
        bu_t = torch.tensor(bu, dtype=torch.long, device=device)
        sc = torch.matmul(u_pe[bu_t], i_pe_t)
        _mask_batch_scores(sc, bu, loader)
        _ = torch.topk(sc, k=20, dim=1)
    _sync(device)
    pe_full_s = time.perf_counter() - t0

    # CPU benchmark (separate CPU copy so GPU model stays intact)
    cpu_dev = torch.device("cpu")
    model_cpu = copy.deepcopy(model).to(cpu_dev)
    ray_cpu = torch.tensor([0.5, 0.5], device=cpu_dev)
    t0 = time.perf_counter()
    for _ in range(5):
        u_pe_c, i_pe_c = model_cpu.predict(ray_cpu)
    adapt_cpu_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    cpu_res = _bench_device_serving(
        u_pe_c, i_pe_c, e_base_u.cpu(), e_base_i.cpu(), e_base_items_norm.cpu(),
        loader, test_users, device=cpu_dev, batch_sizes=list(batch_sizes),
        n_stream=50, n_batch_users=256, top_k=20,
    )

    return {
        "batch_sizes": list(batch_sizes),
        "pephn_adapt_gpu_ms": float(adapt_gpu_ms),
        "pephn_adapt_cpu_ms": float(adapt_cpu_ms),
        "pephn_gpu_full_catalog": {
            "n_users": n_full,
            "total_sec": float(pe_full_s),
            "ms_per_user": float(pe_full_s * 1000.0 / n_full),
        },
        "gpu": gpu_res,
        "cpu": cpu_res,
    }


@torch.no_grad()
def benchmark_gpu_serving_latency_3way(
    model,
    e_base_u: torch.Tensor,
    e_base_i: torch.Tensor,
    e_base_items_norm: torch.Tensor,
    loader,
    test_users: List[int],
    device: torch.device,
    batch_sizes: List[int] = (1, 8, 32, 128, 500),
    n_stream: int = 200,
    n_batch_users: int = 2000,
    top_k: int = 20,
    is_tail_mask_t: Optional[torch.Tensor] = None,
) -> Dict:
    """GPU-only serving latency comparing PE-PHN (3-task), Hybrid (C=100/500), MMR (C=100/500),
    and optionally 3-term Fair-MMR (C=100/500) when `is_tail_mask_t` is provided.

    Reports both:
      - fixed-ray   : ray adaptation amortized once globally
      - dynamic-ray : includes per-batch model.predict(ray) adaptation overhead
    """
    model.eval()
    ray = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], device=device)

    # 1. Measure 1-time GPU ray adaptation cost
    for _ in range(10):
        u_pe, i_pe = model.predict(ray)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(30):
        u_pe, i_pe = model.predict(ray)
    _sync(device)
    adapt_ms = float((time.perf_counter() - t0) * 1000.0 / 30.0)

    i_pe_t = i_pe.T.contiguous()
    i_base_t = e_base_i.T.contiguous()

    # Warm-up kernels
    w_t = torch.tensor(test_users[:8], dtype=torch.long, device=device)
    _ = torch.topk(torch.matmul(u_pe[w_t], i_pe_t), k=top_k, dim=1)
    _tv, _ti = torch.topk(torch.matmul(e_base_u[w_t], i_base_t), k=100, dim=1)
    _rel = (_tv - _tv.min(1, keepdim=True).values) / (_tv.max(1, keepdim=True).values - _tv.min(1, keepdim=True).values + 1e-8)
    _ = mmr_greedy_batch(_ti, _rel, e_base_items_norm, lam=0.5, top_k=top_k)
    if is_tail_mask_t is not None:
        _ = fair_mmr_greedy_batch(_ti, _rel, e_base_items_norm, is_tail_mask_t, ray=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), top_k=top_k)
    _sync(device)

    def _run_retrieval_only(u_mat, i_mat_t, uids):
        _sync(device)
        ts = time.perf_counter()
        bu_t = torch.tensor(uids, dtype=torch.long, device=device)
        sc = torch.matmul(u_mat[bu_t], i_mat_t)
        _mask_batch_scores(sc, uids, loader)
        _ = torch.topk(sc, k=top_k, dim=1)
        _sync(device)
        return (time.perf_counter() - ts) * 1000.0

    def _run_mmr_style(u_mat, i_mat_t, uids, cand_k):
        _sync(device)
        ts = time.perf_counter()
        bu_t = torch.tensor(uids, dtype=torch.long, device=device)
        sc = torch.matmul(u_mat[bu_t], i_mat_t)
        _mask_batch_scores(sc, uids, loader)
        tv, ti = torch.topk(sc, k=cand_k, dim=1)
        rel = (tv - tv.min(1, keepdim=True).values) / (tv.max(1, keepdim=True).values - tv.min(1, keepdim=True).values + 1e-8)
        _ = mmr_greedy_batch(ti, rel, e_base_items_norm, lam=0.5, top_k=top_k)
        _sync(device)
        return (time.perf_counter() - ts) * 1000.0

    def _run_fair_mmr_style(u_mat, i_mat_t, uids, cand_k):
        _sync(device)
        ts = time.perf_counter()
        bu_t = torch.tensor(uids, dtype=torch.long, device=device)
        sc = torch.matmul(u_mat[bu_t], i_mat_t)
        _mask_batch_scores(sc, uids, loader)
        tv, ti = torch.topk(sc, k=cand_k, dim=1)
        rel = (tv - tv.min(1, keepdim=True).values) / (tv.max(1, keepdim=True).values - tv.min(1, keepdim=True).values + 1e-8)
        _ = fair_mmr_greedy_batch(
            ti, rel, e_base_items_norm, is_tail_mask_t,
            ray=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), top_k=top_k,
        )
        _sync(device)
        return (time.perf_counter() - ts) * 1000.0

    # 2. Per-user online streaming (batch_size = 1)
    stream_users = test_users[:n_stream]
    samples = {
        "pephn_fixed": [],
        "pephn_dynamic": [],
        "mmr_c100": [],
        "hybrid_c100": [],
        "mmr_c500": [],
        "hybrid_c500": [],
    }
    if is_tail_mask_t is not None:
        samples["fair_mmr_c100"] = []
        samples["fair_mmr_c500"] = []

    for uid in stream_users:
        t_pe = _run_retrieval_only(u_pe, i_pe_t, [uid])
        samples["pephn_fixed"].append(t_pe)
        samples["pephn_dynamic"].append(t_pe + adapt_ms)
        samples["mmr_c100"].append(_run_mmr_style(e_base_u, i_base_t, [uid], 100))
        samples["hybrid_c100"].append(_run_mmr_style(u_pe, i_pe_t, [uid], 100))
        samples["mmr_c500"].append(_run_mmr_style(e_base_u, i_base_t, [uid], 500))
        samples["hybrid_c500"].append(_run_mmr_style(u_pe, i_pe_t, [uid], 500))
        if is_tail_mask_t is not None:
            samples["fair_mmr_c100"].append(_run_fair_mmr_style(e_base_u, i_base_t, [uid], 100))
            samples["fair_mmr_c500"].append(_run_fair_mmr_style(e_base_u, i_base_t, [uid], 500))

    per_user = {k: _stats_ms(v) for k, v in samples.items()}
    per_user["n_requests"] = n_stream

    # 3. Per-batch sweep across batch_sizes
    batch_sweep = {}
    for bs in batch_sizes:
        if bs == 1:
            row1 = {
                "pephn_fixed_ms": per_user["pephn_fixed"]["mean_ms"],
                "pephn_dynamic_ms": per_user["pephn_dynamic"]["mean_ms"],
                "mmr_c100_ms": per_user["mmr_c100"]["mean_ms"],
                "hybrid_c100_ms": per_user["hybrid_c100"]["mean_ms"],
                "hybrid_c100_dyn_ms": per_user["hybrid_c100"]["mean_ms"] + adapt_ms,
                "mmr_c500_ms": per_user["mmr_c500"]["mean_ms"],
                "hybrid_c500_ms": per_user["hybrid_c500"]["mean_ms"],
                "hybrid_c500_dyn_ms": per_user["hybrid_c500"]["mean_ms"] + adapt_ms,
                "n_users": n_stream,
            }
            if is_tail_mask_t is not None:
                row1["fair_mmr_c100_ms"] = per_user["fair_mmr_c100"]["mean_ms"]
                row1["fair_mmr_c500_ms"] = per_user["fair_mmr_c500"]["mean_ms"]
            batch_sweep["1"] = row1
            continue

        n_eval = min(max(bs, (n_batch_users // bs) * bs), len(test_users))
        eval_users = test_users[:n_eval]

        t_pe_tot = 0.0
        for start in range(0, n_eval, bs):
            t_pe_tot += _run_retrieval_only(u_pe, i_pe_t, eval_users[start : start + bs])
        pe_fixed_ms = t_pe_tot / float(n_eval)
        pe_dyn_ms = pe_fixed_ms + (adapt_ms / float(bs))

        res_row = {
            "pephn_fixed_ms": float(pe_fixed_ms),
            "pephn_dynamic_ms": float(pe_dyn_ms),
            "n_users": n_eval,
        }
        for label, u_mat, i_mat_t, ck in [
            ("mmr_c100", e_base_u, i_base_t, 100),
            ("hybrid_c100", u_pe, i_pe_t, 100),
            ("mmr_c500", e_base_u, i_base_t, 500),
            ("hybrid_c500", u_pe, i_pe_t, 500),
        ]:
            sub_bs = min(bs, 128) if ck == 500 else bs
            t_tot = 0.0
            for start in range(0, n_eval, sub_bs):
                t_tot += _run_mmr_style(u_mat, i_mat_t, eval_users[start : min(start + sub_bs, n_eval)], ck)
            ms_u = float(t_tot / float(n_eval))
            res_row[f"{label}_ms"] = ms_u
            if label.startswith("hybrid"):
                res_row[f"{label}_dyn_ms"] = float(ms_u + adapt_ms / float(bs))

        if is_tail_mask_t is not None:
            for label, ck in [("fair_mmr_c100", 100), ("fair_mmr_c500", 500)]:
                sub_bs = min(bs, 128) if ck == 500 else bs
                t_tot = 0.0
                for start in range(0, n_eval, sub_bs):
                    t_tot += _run_fair_mmr_style(
                        e_base_u, i_base_t, eval_users[start : min(start + sub_bs, n_eval)], ck
                    )
                res_row[f"{label}_ms"] = float(t_tot / float(n_eval))
        batch_sweep[str(bs)] = res_row

    return {
        "batch_sizes": list(batch_sizes),
        "pephn_adapt_gpu_ms": adapt_ms,
        "per_user_batch1": per_user,
        "batch_sweep": batch_sweep,
    }
