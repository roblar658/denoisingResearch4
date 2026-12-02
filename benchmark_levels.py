"""
Multi-level noise benchmark across 4 noise strengths (0.05, 0.12, 0.22, 0.32)
and all 8 noise types, comparing Classical Auto-ROF vs Improved Adaptive ROF.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from parallel_runner import NoiseRunResult, load_image, run_multilevel_benchmark
from rof_denoise import generate_test_image


def render_multilevel_figure(
    summary: Dict[float, Tuple[List[NoiseRunResult], float]],
    image_label: str = "Image",
    fig: Optional[Figure] = None,
) -> Figure:
    """
    Plot PSNR vs Noise Strength curves for all 8 noise types (2x4 grid).
    Accepts an optional Matplotlib `Figure` (safe for embedding inside Tkinter GUI).
    """
    strengths = sorted(summary.keys())
    sample_res = summary[strengths[0]][0]
    n_models = len(sample_res)

    if fig is None:
        fig = plt.figure(figsize=(18, 8.5), dpi=120)
    else:
        fig.clear()

    axes_flat = fig.subplots(2, 4).ravel()

    avg_cls_all, avg_imp_all = [], []
    for idx in range(n_models):
        ax = axes_flat[idx]
        name = sample_res[idx].name
        p_noisy = [summary[s][0][idx].noisy_psnr for s in strengths]
        p_cls = [summary[s][0][idx].classic_psnr for s in strengths]
        p_imp = [summary[s][0][idx].improved_psnr for s in strengths]

        # Replace inf (noiseless) with finite display cap so matplotlib never fails
        p_noisy_f = [min(v, 60.0) if np.isfinite(v) else 60.0 for v in p_noisy]
        p_cls_f = [min(v, 60.0) if np.isfinite(v) else 60.0 for v in p_cls]
        p_imp_f = [min(v, 60.0) if np.isfinite(v) else 60.0 for v in p_imp]

        avg_cls_all.append(float(np.mean(p_cls_f)))
        avg_imp_all.append(float(np.mean(p_imp_f)))

        ax.plot(strengths, p_noisy_f, "o--", color="#7f8c8d", linewidth=1.4, label="Noisy")
        ax.plot(strengths, p_cls_f, "s-", color="#e67e22", linewidth=1.8, label="Klassisk ROF")
        ax.plot(strengths, p_imp_f, "^-", color="#1e8449", linewidth=2.2, label="Forbedret")

        for s, pc, pi in zip(strengths, p_cls_f, p_imp_f):
            ax.annotate(
                f"{pi - pc:+.1f}",
                (s, pi),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7.5,
                fontweight="bold",
                color="darkgreen" if pi >= pc else "darkred",
            )

        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel(r"Støystyrke ($\sigma$)")
        ax.set_ylabel("PSNR (dB)")
        y_lo = min(p_noisy_f + p_cls_f + p_imp_f)
        y_hi = max(p_noisy_f + p_cls_f + p_imp_f)
        ax.set_ylim(max(0.0, y_lo - 2.0), y_hi + max(3.5, (y_hi - y_lo) * 0.16))
        ax.set_xticks(strengths)
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    total_wall = sum(summary[s][1] for s in strengths)
    mean_delta = float(np.mean(avg_imp_all) - np.mean(avg_cls_all))
    fig.suptitle(
        f"Fler-nivå støytest ({image_label}) — Forbedret vs Klassisk ROF "
        f"(snitt netto løft: {mean_delta:+.2f} dB over {len(strengths)} nivåer | "
        f"total tid: {total_wall:.0f} ms)",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(pad=1.4, w_pad=1.6, h_pad=1.8, rect=(0.01, 0.01, 0.99, 0.93))
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-level ROF benchmark.")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument("--max-dim", type=int, default=640, help="Max image dimension")
    parser.add_argument("--out", type=str, default="rof_adaptive_multilevel.png", help="Output PNG")
    parser.add_argument("--show", action="store_true", help="Display figure interactively")
    args = parser.parse_args()

    if args.image:
        clean = load_image(args.image, max_dim=args.max_dim)
        label = f"{os.path.basename(args.image)} ({clean.shape[1]}x{clean.shape[0]})"
    else:
        clean = generate_test_image(256, channels=3).astype(np.float32)
        label = "Synthetic 256x256 RGB"

    strengths = (0.05, 0.12, 0.22, 0.32)
    summary = run_multilevel_benchmark(clean, strengths=strengths, compare_classic=True)

    for s in strengths:
        results, wall_ms = summary[s]
        avg_n = np.mean([r.noisy_psnr for r in results])
        avg_c = np.mean([r.classic_psnr for r in results])
        avg_i = np.mean([r.improved_psnr for r in results])
        print(f"\n=== Strength = {s:.2f} | Wall time (adaptive+classic): {wall_ms:.0f} ms ===")
        for r in results:
            print(
                f"  {r.name:21s} | Noisy={r.noisy_psnr:5.2f} | "
                f"Classic={r.classic_psnr:5.2f} | adaptive={r.improved_psnr:5.2f} "
                f"({r.improved_psnr - r.classic_psnr:+6.2f} dB) | "
                f"{r.improved_ms:5.0f} ms | {r.regime_label}"
            )
        print(
            f"  >> AVG: Noisy={avg_n:.2f} -> Classic={avg_c:.2f} -> adaptive={avg_i:.2f} "
            f"(net {avg_i - avg_c:+.2f} dB over Classic)"
        )

    fig = render_multilevel_figure(summary, image_label=label)
    fig.savefig(args.out, dpi=150)
    print(f"\nSaved multi-level chart to {args.out}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
