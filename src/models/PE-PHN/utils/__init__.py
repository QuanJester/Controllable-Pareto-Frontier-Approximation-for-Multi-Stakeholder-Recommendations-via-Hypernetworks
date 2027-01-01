"""Reusable utilities for PE-PHN experiments (losses, metrics, MMR, latency, plotting)."""

from .losses import (
    bpr_loss_fn,
    epo_backward_step,
    measure_initial_grad_norms,
    measure_initial_grad_norms_3task,
    solve_epo_alpha,
    zscore_div_and_fairness_losses,
    zscore_diversity_loss,
)
from .metrics import (
    EvalContext,
    build_head_tail_mask,
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    compute_metrics_from_topk,
    evaluate_embeddings,
    get_topk_items,
    precompute_nontrain_candidates,
    run_shuffle_invariance_test,
)
from .mmr import (
    evaluate_fair_mmr_simplex,
    evaluate_mmr_sweep,
    fair_mmr_greedy_batch,
    mmr_greedy_batch,
    predict_3corner_core_interp,
    predict_linear_core_interp,
)
from .latency import benchmark_gpu_serving_latency_3way, benchmark_serving_latency
from .plotting import generate_exp01_plots, generate_exp02_plot, generate_exp03_plots

__all__ = [
    "EvalContext",
    "bpr_loss_fn",
    "zscore_diversity_loss",
    "zscore_div_and_fairness_losses",
    "measure_initial_grad_norms",
    "measure_initial_grad_norms_3task",
    "solve_epo_alpha",
    "epo_backward_step",
    "build_head_tail_mask",
    "precompute_nontrain_candidates",
    "get_topk_items",
    "compute_metrics_from_topk",
    "evaluate_embeddings",
    "run_shuffle_invariance_test",
    "compute_hypervolume_2d",
    "compute_hypervolume_3d",
    "mmr_greedy_batch",
    "fair_mmr_greedy_batch",
    "evaluate_mmr_sweep",
    "evaluate_fair_mmr_simplex",
    "predict_linear_core_interp",
    "predict_3corner_core_interp",
    "benchmark_serving_latency",
    "benchmark_gpu_serving_latency_3way",
    "generate_exp01_plots",
    "generate_exp02_plot",
    "generate_exp03_plots",
]
