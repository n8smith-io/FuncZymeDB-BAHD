#!/usr/bin/env python3
# Utilities for inspecting embedding matrices (samples x features).

import numpy as np


def _eigs_from_cov(cov):
    "Return eigenvalues/vectors sorted in descending order."
    w, v = np.linalg.eigh(cov)
    idx = np.argsort(w)[::-1]
    return w[idx], v[:, idx]


def compute_metrics(X):
    "Compute PCA/covariance diagnostics for a 2D matrix."
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix, received shape {X.shape}")
    n_samples, n_features = X.shape
    metrics = {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "pc1_evr": None,
        "lambda1_over_lambda2": None,
        "overall_condition_number": None,
        "rank1_rel_frobenius": None,
    }
    if n_samples < 2 or n_features == 0:
        return metrics

    Xc = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(Xc, rowvar=False, bias=False)
    eigvals, eigvecs = _eigs_from_cov(cov)
    if eigvals.size == 0:
        return metrics

    total = float(np.sum(eigvals))
    lam1 = float(eigvals[0])
    metrics["pc1_evr"] = lam1 / total if total > 0 else None
    if eigvals.size > 1:
        lam2 = float(eigvals[1])
        metrics["lambda1_over_lambda2"] = lam1 / lam2 if lam2 > 0 else np.inf
    pos = eigvals[eigvals > 0]
    if pos.size > 1:
        metrics["overall_condition_number"] = float(pos[0] / pos[-1])
    elif pos.size == 1:
        metrics["overall_condition_number"] = np.inf

    v1 = eigvecs[:, :1]
    cov_rank1 = lam1 * (v1 @ v1.T)
    num = np.linalg.norm(cov - cov_rank1, ord='fro')
    den = np.linalg.norm(cov, ord='fro')
    metrics["rank1_rel_frobenius"] = float(num / den) if den > 0 else 0.0
    return metrics


def drop_constant_columns(X, atol=0.0):
    "Remove columns with near-zero standard deviation."
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    std = X.std(axis=0)
    keep = std > atol
    if keep.all():
        return X, keep
    return X[:, keep], keep


def safe_corrcoef(X, atol=1e-12):
    "Correlation matrix avoiding NaNs by dropping zero-variance columns."
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    std = X.std(axis=0, ddof=1)
    keep = std > atol
    Xk = X[:, keep]
    if Xk.size == 0:
        return np.empty((0, 0)), keep
    Xk -= Xk.mean(axis=0, keepdims=True)
    stdk = Xk.std(axis=0, ddof=1)
    Xn = Xk / stdk
    R = (Xn.T @ Xn) / (Xn.shape[0] - 1)
    return R, keep


def deduplicate_rows(X):
    "Remove exact duplicate rows."
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    view = np.ascontiguousarray(X).view([('', X.dtype)] * X.shape[1])
    _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)
    unique_rows = X[np.unique(inv)]
    return unique_rows, counts, inv


def near_duplicate_groups(X, tol=0.0):
    "Group rows that are equal up to a tolerance."
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    if tol <= 0:
        _, _, inv = deduplicate_rows(X)
        return inv
    rounded = np.round(X / tol) * tol
    view = np.ascontiguousarray(rounded).view([('', rounded.dtype)] * rounded.shape[1])
    _, inv = np.unique(view, return_inverse=True)
    return inv


def filter_pad_rows(X, pad_values=(0,), require_all=True):
    "Remove rows composed entirely (or mostly) of specified pad/none values."
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    is_pad = np.isin(X, pad_values)
    if require_all:
        drop = is_pad.all(axis=1)
    else:
        thresh = int(0.75 * X.shape[1])
        drop = is_pad.sum(axis=1) >= thresh
    keep = ~drop
    return X[keep], keep
