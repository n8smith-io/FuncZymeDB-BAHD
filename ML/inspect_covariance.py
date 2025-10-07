#!/usr/bin/env python3
"""Inspect covariance diagnostics and save basic plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "covariance",
        help="Path to covariance matrix saved as a NumPy .npy file.",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Directory where plots and outputs will be written (created if missing).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional prefix for output filenames; defaults to covariance file stem.",
    )
    return parser.parse_args()


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved plot to {path}")


def main() -> None:
    args = parse_args()
    cov_path = Path(args.covariance)
    if not cov_path.is_file():
        raise FileNotFoundError(f"Covariance file not found: {cov_path}")

    cov = np.load(cov_path)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Expected square 2D covariance matrix, got shape {cov.shape}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix else cov_path.stem

    print(f"[INFO] Loaded covariance matrix from {cov_path}")
    print(f"[INFO] Matrix shape: {cov.shape}")
    print(f"[INFO] Symmetric? {np.allclose(cov, cov.T, atol=1e-8)}")

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    total_var = float(np.sum(eigvals)) if eigvals.size else 0.0
    evr_pc1 = float(eigvals[0] / total_var) if total_var > 0 and eigvals.size else None
    cond12 = float(eigvals[0] / eigvals[1]) if eigvals.size > 1 and eigvals[1] > 0 else float("inf")
    pos = eigvals[eigvals > 0]
    kappa = float(pos[0] / pos[-1]) if pos.size > 1 else float("inf")

    if evr_pc1 is not None:
        print(f"PC1 explained variance ratio: {evr_pc1:.6f}")
    else:
        print("PC1 explained variance ratio: N/A")
    print(f"Condition number (λ1/λ2):     {cond12:.3e}")
    print(f"Overall condition number:      {kappa:.3e}")

    v1 = eigvecs[:, 0][:, None]
    cov_rank1 = eigvals[0] * (v1 @ v1.T) if eigvals.size else np.zeros_like(cov)
    rel_err = float(np.linalg.norm(cov - cov_rank1, ord="fro") / np.linalg.norm(cov, ord="fro"))
    print(f"Relative Frobenius error vs. rank-1: {rel_err:.3e}")

    x_axis = np.arange(1, eigvals.size + 1)

    fig = plt.figure()
    plt.plot(x_axis, eigvals, marker="o")
    plt.xlabel("Component")
    plt.ylabel("Eigenvalue")
    plt.title("Scree plot (eigenvalues)")
    save_plot(fig, out_dir / f"{prefix}_scree.png")

    if total_var > 0:
        evr = eigvals / total_var
        fig = plt.figure()
        plt.plot(x_axis, evr, marker="o")
        plt.xlabel("Component")
        plt.ylabel("Explained variance ratio")
        plt.title("Explained variance by component")
        save_plot(fig, out_dir / f"{prefix}_evr.png")

    fig = plt.figure(figsize=(6, 5))
    im = plt.imshow(cov, aspect="auto", cmap="viridis")
    plt.colorbar(im, shrink=0.8)
    plt.title("Covariance matrix heatmap")
    plt.xlabel("Feature index")
    plt.ylabel("Feature index")
    save_plot(fig, out_dir / f"{prefix}_cov_heatmap.png")


if __name__ == "__main__":
    main()
