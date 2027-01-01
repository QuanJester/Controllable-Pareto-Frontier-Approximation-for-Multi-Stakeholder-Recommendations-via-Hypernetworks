"""Reusable utilities for PE-PHN experiments (losses, metrics, MMR, latency, plotting)."""

from .losses import bpr_loss_fn, measure_initial_grad_norms, zscore_diversity_loss
from .metrics import (
    EvalContext,
    compute_hypervolume_2d,
    compute_metrics_from_topk,
    evaluate_embeddings,
    get_topk_items,
    precompute_nontrain_candidates,
    run_shuffle_invariance_test,
)
from .mmr import evaluate_mmr_sweep, mmr_greedy_batch, predict_linear_core_interp
from .latency import benchmark_serving_latency
from .plotting import generate_exp01_plots

__all__ = [
    "EvalContext",
    "bpr_loss_fn",
    "zscore_diversity_loss",
    "measure_initial_grad_norms",
    "precompute_nontrain_candidates",
    "get_topk_items",
    "compute_metrics_from_topk",
    "evaluate_embeddings",
    "run_shuffle_invariance_test",
    "compute_hypervolume_2d",
    "mmr_greedy_batch",
    "evaluate_mmr_sweep",
    "predict_linear_core_interp",
    "benchmark_serving_latency",
    "generate_exp01_plots",
]
