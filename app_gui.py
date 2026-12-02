"""
Interactive GUI for Improved Adaptive ROF:
  - Upload any image (PNG, JPG, BMP, TIFF, WebP)
  - Choose noise strength via slider or quick presets (0.05, 0.12, 0.22, 0.32)
  - Run all 8 noise types in parallel (fast ThreadPool default, or ProcessPool)
  - Tab 1: 8-noise visual grid (Noisy | Klassisk ROF | Forbedret ROF)
  - Tab 2: 2x2 analytical graph dashboard
  - Tab 3: Multi-level stress test (0.05, 0.12, 0.22, 0.32) on the loaded image

CLI usage:
    python app_gui.py
    python app_gui.py --image photo.png
    python app_gui.py --no-gui --image photo.png
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import threading
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from benchmark_levels import render_multilevel_figure
from parallel_runner import NoiseRunResult, load_image, run_all_8_parallel, run_multilevel_benchmark
from rof_denoise import generate_test_image


def _short_label(name: str) -> str:
    return name.split(". ", 1)[-1].split(" (", 1)[0]


def _short_regime(label: str) -> str:
    mapping = {
        "KLT-Bregman + Wiener-NLM": "KLT-Breg+NLM",
        "Bitpacked SWAR + TV-L1": "SWAR+TV-L1",
        "Harmonisk rFFT Notch + Bregman": "rFFT-Notch",
        "Heteroskedastisk KLT-Bregman": "Hetero-Breg+NLM",
        "Anscombe VST + Bregman": "Anscombe+NLM",
        "2. ordens TGV": "TGV2",
    }
    return mapping.get(label, label[:16])


def render_results_figure(
    clean: np.ndarray,
    results: List[NoiseRunResult],
    total_wall_ms: float,
    compare_classic: bool = True,
    fig: Optional[Figure] = None,
) -> Figure:
    """Draw all 8 noise types in a 4x6 (with classic) or 4x4 grid."""
    if fig is None:
        fig = plt.figure(figsize=(19 if compare_classic else 16, 11), dpi=110)
    else:
        fig.clear()

    cmap = "gray" if clean.ndim == 2 else None
    cols = 6 if compare_classic else 4
    axes = fig.subplots(4, cols)

    for idx, res in enumerate(results):
        row = idx // 2
        step = 3 if compare_classic else 2
        c0 = (idx % 2) * step

        fs_tile = 6.8 if compare_classic else 8.0
        ax_noisy = axes[row, c0]
        ax_noisy.imshow(res.noisy, cmap=cmap, vmin=0.0, vmax=1.0)
        ax_noisy.set_title(
            f"{res.name}\n{res.noisy_psnr:.1f}dB | S:{res.noisy_ssim:.2f} E:{res.noisy_epi:.2f}",
            fontsize=fs_tile,
            fontweight="bold",
            pad=3,
        )
        ax_noisy.axis("off")

        if compare_classic:
            ax_cls = axes[row, c0 + 1]
            cls_gain = res.classic_psnr - res.noisy_psnr
            ax_cls.imshow(res.classic_denoised, cmap=cmap, vmin=0.0, vmax=1.0)
            ax_cls.set_title(
                f"Klassisk: {res.classic_psnr:.1f}dB ({cls_gain:+.1f})\nS:{res.classic_ssim:.2f} | E:{res.classic_epi:.2f}",
                fontsize=fs_tile,
                color="#555555",
                pad=3,
            )
            ax_cls.axis("off")
            ax_imp = axes[row, c0 + 2]
        else:
            ax_imp = axes[row, c0 + 1]

        imp_gain = res.improved_psnr - res.noisy_psnr
        ax_imp.imshow(res.improved_denoised, cmap=cmap, vmin=0.0, vmax=1.0)
        title_imp = (
            f"Forb: {res.improved_psnr:.1f}dB | S:{res.improved_ssim:.2f} E:{res.improved_epi:.2f}\n"
            f"{_short_regime(res.regime_label)} ({res.improved_ms:.0f}ms)"
        )
        ax_imp.set_title(
            title_imp,
            fontsize=fs_tile,
            fontweight="bold",
            color="darkgreen" if imp_gain > 0 else "darkred",
            pad=3,
        )
        ax_imp.axis("off")

    avg_imp_gain = float(np.mean([r.improved_psnr - r.noisy_psnr for r in results]))
    if compare_classic:
        avg_cls_gain = float(np.mean([r.classic_psnr - r.noisy_psnr for r in results]))
        title_str = (
            f"Forbedret Adaptiv ROF vs Klassisk ROF (8 støytyper parallelt) — "
            f"Snitt gevinst: {avg_cls_gain:+.2f} dB -> {avg_imp_gain:+.2f} dB "
            f"({avg_imp_gain - avg_cls_gain:+.2f} dB) | Tid: {total_wall_ms:.0f} ms"
        )
    else:
        sum_ms = sum(r.improved_ms for r in results)
        speedup = sum_ms / max(total_wall_ms, 1e-6)
        title_str = (
            f"Forbedret Adaptiv ROF på 8 støytyper (parallelt) — "
            f"Snitt PSNR-gevinst: {avg_imp_gain:+.2f} dB | "
            f"Tid: {total_wall_ms:.0f} ms ({speedup:.1f}x parallell)"
        )

    fig.suptitle(title_str, fontsize=10.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.915, bottom=0.015, wspace=0.14, hspace=0.34)
    return fig


def render_graphs_figure(
    results: List[NoiseRunResult],
    total_wall_ms: float,
    compare_classic: bool = True,
    fig: Optional[Figure] = None,
) -> Figure:
    """Draw a 2x2 analytical graph dashboard summarizing all 8 parallel runs."""
    if fig is None:
        fig = plt.figure(figsize=(16, 10), dpi=110)
    else:
        fig.clear()

    axes = fig.subplots(2, 2)
    labels = [_short_label(r.name) for r in results]
    x = np.arange(len(results))
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(results)))

    # Panel 1: PSNR comparison
    ax1 = axes[0, 0]
    noisy_psnrs = [min(r.noisy_psnr, 60.0) if np.isfinite(r.noisy_psnr) else 60.0 for r in results]
    cls_psnrs = [min(r.classic_psnr, 60.0) if np.isfinite(r.classic_psnr) else 60.0 for r in results]
    imp_psnrs = [min(r.improved_psnr, 60.0) if np.isfinite(r.improved_psnr) else 60.0 for r in results]

    if compare_classic:
        w = 0.27
        ax1.bar(x - w, noisy_psnrs, w, label="Noisy", color="#95a5a6")
        ax1.bar(x, cls_psnrs, w, label="Klassisk Auto-ROF", color="#f39c12")
        bars_imp = ax1.bar(x + w, imp_psnrs, w, label="Forbedret ROF", color="#1e8449")
    else:
        w = 0.36
        ax1.bar(x - w / 2, noisy_psnrs, w, label="Noisy", color="#95a5a6")
        bars_imp = ax1.bar(x + w / 2, imp_psnrs, w, label="Forbedret ROF", color="#1e8449")

    for i, bar in enumerate(bars_imp):
        gain = imp_psnrs[i] - noisy_psnrs[i]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            imp_psnrs[i] + 0.6,
            f"{gain:+.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="darkgreen",
        )

    ax1.set_title("PSNR-sammenligning (Noisy vs Klassisk vs Forbedret ROF)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylim(0, max(imp_psnrs + cls_psnrs + noisy_psnrs) * 1.24 + 2.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Net improvement over Classic ROF
    ax2 = axes[0, 1]
    if compare_classic:
        deltas = [imp_psnrs[i] - cls_psnrs[i] for i in range(len(results))]
        bar_cols = ["#27ae60" if d >= 0 else "#c0392b" for d in deltas]
        bars_d = ax2.barh(x, deltas, color=bar_cols, alpha=0.9)
        ax2.axvline(0.0, color="black", linewidth=1.0)
        max_abs = max(abs(d) for d in deltas) if deltas else 1.0
        max_pos = max(max(deltas), 1.0) if deltas else 1.0
        min_neg = min(min(deltas), 0.0) if deltas else 0.0
        for bar, d, r in zip(bars_d, deltas, results):
            # Always place text to the right of max(d, 0) so it NEVER collides with y-axis labels!
            x_txt = max(d, 0.0) + max_pos * 0.025
            ax2.text(
                x_txt,
                bar.get_y() + bar.get_height() / 2,
                f"{d:+.2f} dB [{_short_regime(r.regime_label)}]",
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight="bold",
                color="#145a32" if d >= 0 else "#922b21",
            )
        ax2.set_xlim(min_neg - max_pos * 0.08, max_pos * 1.72 + 1.5)
        ax2.set_title("Netto PSNR-forbedring over Klassisk Auto-ROF (+dB)", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Forbedring (dB)")
    else:
        gains = [imp_psnrs[i] - noisy_psnrs[i] for i in range(len(results))]
        bars_d = ax2.barh(x, gains, color=colors, alpha=0.9)
        for bar, g, r in zip(bars_d, gains, results):
            ax2.text(
                g + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{g:+.1f} dB [{r.regime_label}]",
                va="center",
                fontsize=8,
            )
        ax2.set_xlim(0, max(gains) * 1.45 + 1.0)
        ax2.set_title("PSNR-gevinst og valgt matematisk metode", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("PSNR-gevinst (dB)")

    ax2.set_yticks(x)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 3: Convergence
    ax3 = axes[1, 0]
    for idx, r in enumerate(results):
        if r.residual_history and r.estimated_std > 1e-8:
            steps = np.arange(1, len(r.residual_history) + 1)
            norm_res = [val / r.estimated_std for val in r.residual_history]
            ax3.plot(
                steps,
                norm_res,
                marker="o",
                markersize=4.5,
                linewidth=1.6,
                color=colors[idx],
                label=f"{labels[idx]} ({_short_regime(r.regime_label)})",
            )
    ax3.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label=r"Mål ($\sigma_r = \hat{\sigma}$)")
    ax3.set_title(r"Konvergens per steg ($\sigma_r / \hat{\sigma}$)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("Steg / syklus")
    ax3.set_ylabel(r"Normalisert residual ($\sigma_r / \hat{\sigma}$)")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper right", fontsize=6.8, ncol=1, framealpha=0.88)

    # Panel 4: Runtime breakdown
    ax4 = axes[1, 1]
    imp_times = [r.improved_ms for r in results]
    if compare_classic:
        cls_times = [r.classic_ms for r in results]
        h = 0.38
        ax4.barh(x - h / 2, cls_times, h, color="#f39c12", alpha=0.85, label="Klassisk Auto-ROF")
        bars_t = ax4.barh(x + h / 2, imp_times, h, color="#1e8449", alpha=0.90, label="Forbedret ROF")
        max_t = max(max(imp_times), max(cls_times), total_wall_ms)
    else:
        bars_t = ax4.barh(x, imp_times, color=colors, alpha=0.88, label="Forbedret ROF")
        max_t = max(max(imp_times), total_wall_ms)

    ax4.axvline(
        total_wall_ms,
        color="#d63031",
        linestyle="--",
        linewidth=1.8,
        label=f"Total parallell tid: {total_wall_ms:.0f} ms",
    )
    for bar, t_ms in zip(bars_t, imp_times):
        ax4.text(
            t_ms + max_t * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{t_ms:.0f} ms",
            va="center",
            fontsize=8,
        )

    ax4.set_yticks(x)
    ax4.set_yticklabels(labels, fontsize=8.5)
    ax4.invert_yaxis()
    ax4.set_xlabel("Tid (ms)")
    ax4.set_xlim(0, max_t * 1.36)
    ax4.set_title("Kjøretid per støytype vs. total parallell tid", fontsize=10.5, fontweight="bold")
    ax4.grid(axis="x", linestyle="--", alpha=0.4)
    ax4.legend(loc="upper right", fontsize=7.8, framealpha=0.88)

    avg_imp_gain = float(np.mean([imp_psnrs[i] - noisy_psnrs[i] for i in range(len(results))]))
    avg_cls_gain = float(np.mean([cls_psnrs[i] - noisy_psnrs[i] for i in range(len(results))]))
    sum_cpu = sum(r.improved_ms + (r.classic_ms if compare_classic else 0.0) for r in results)
    speedup = sum_cpu / max(total_wall_ms, 1e-6)
    fig.suptitle(
        f"Forbedret ROF Grafresultater — Snitt gevinst: {avg_imp_gain:+.2f} dB "
        f"(Klassisk: {avg_cls_gain:+.2f} dB, netto {avg_imp_gain - avg_cls_gain:+.2f} dB) | "
        f"Speedup: {speedup:.1f}x ({total_wall_ms:.0f} ms)",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(pad=1.5, w_pad=2.0, h_pad=2.0, rect=(0.01, 0.01, 0.99, 0.94))
    return fig


def launch_gui(initial_image_path: Optional[str] = None, initial_strength: float = 0.12) -> None:
    """Launch the Tkinter + Matplotlib 3-tab interactive application."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.title("Forbedret Adaptiv ROF — 8 støytyper parallelt")
    root.geometry("1540x960")

    state = {
        "clean": (
            load_image(initial_image_path)
            if initial_image_path
            else generate_test_image(256, channels=3).astype(np.float32)
        ),
        "path": initial_image_path or "Syntetisk testbilde (256x256)",
        "running": False,
        "closed": False,
        "last_results": None,
        "last_wall_ms": 0.0,
    }

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(side=tk.TOP, fill=tk.X)

    btn_upload = ttk.Button(ctrl, text="Last opp bilde...")
    btn_upload.pack(side=tk.LEFT, padx=(0, 6))

    btn_run = ttk.Button(ctrl, text="Kjør 8 støytyper")
    btn_run.pack(side=tk.LEFT, padx=(0, 6))

    btn_multi = ttk.Button(ctrl, text="Kjør 4 støynivåer (0.05–0.32)")
    btn_multi.pack(side=tk.LEFT, padx=(0, 6))

    btn_save = ttk.Button(ctrl, text="Lagre PNG")
    btn_save.pack(side=tk.LEFT, padx=(0, 10))

    ttk.Label(ctrl, text="Støy:").pack(side=tk.LEFT)
    strength_var = tk.DoubleVar(value=initial_strength)
    strength_lbl = ttk.Label(ctrl, text=f"{initial_strength:.2f}", width=4)

    def _on_slider(_val: str) -> None:
        strength_lbl.config(text=f"{strength_var.get():.2f}")

    slider = ttk.Scale(
        ctrl, from_=0.04, to=0.35, variable=strength_var,
        orient=tk.HORIZONTAL, length=110, command=_on_slider,
    )
    slider.pack(side=tk.LEFT, padx=3)
    strength_lbl.pack(side=tk.LEFT, padx=(0, 6))

    # Quick preset buttons for low/med/high/extreme noise
    for preset in (0.05, 0.12, 0.22, 0.32):
        def _set_p(val: float = preset) -> None:
            strength_var.set(val)
            strength_lbl.config(text=f"{val:.2f}")
            _run_async()
        ttk.Button(ctrl, text=f"{preset:.2f}", width=4, command=_set_p).pack(side=tk.LEFT, padx=1)

    compare_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(ctrl, text="vs Klassisk", variable=compare_var).pack(side=tk.LEFT, padx=(8, 6))

    status_var = tk.StringVar(value=f"Bilde: {state['path']}")
    ttk.Label(ctrl, textvariable=status_var).pack(side=tk.LEFT, padx=6)

    notebook = ttk.Notebook(root)
    notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    tab_images = ttk.Frame(notebook)
    tab_graphs = ttk.Frame(notebook)
    tab_multi = ttk.Frame(notebook)
    notebook.add(tab_images, text="Bilder (8 støytyper)")
    notebook.add(tab_graphs, text="Grafer & Sammenligning")
    notebook.add(tab_multi, text="Fler-nivå (0.05–0.32)")

    fig_img = Figure(figsize=(16, 9.2), dpi=100)
    canvas_img = FigureCanvasTkAgg(fig_img, master=tab_images)
    canvas_img.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas_img, tab_images).update()

    fig_graph = Figure(figsize=(16, 9.2), dpi=100)
    canvas_graph = FigureCanvasTkAgg(fig_graph, master=tab_graphs)
    canvas_graph.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas_graph, tab_graphs).update()

    fig_multi = Figure(figsize=(16, 9.2), dpi=100)
    canvas_multi = FigureCanvasTkAgg(fig_multi, master=tab_multi)
    canvas_multi.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    NavigationToolbar2Tk(canvas_multi, tab_multi).update()

    def _on_close() -> None:
        state["closed"] = True
        try:
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", _on_close)

    def _safe_ui(fn) -> None:
        if state["closed"]:
            return
        try:
            root.after(0, lambda: None if state["closed"] else fn())
        except Exception:
            pass

    def _set_busy(busy: bool) -> None:
        state["running"] = busy
        st = tk.DISABLED if busy else tk.NORMAL
        btn_upload.config(state=st)
        btn_run.config(state=st)
        btn_multi.config(state=st)
        btn_save.config(state=st)

    def _run_async() -> None:
        if state["running"]:
            return
        _set_busy(True)
        status_var.set("Kjører 8 støytyper + Forbedret ROF parallelt...")
        clean_copy = state["clean"].copy()
        s_val = float(strength_var.get())
        cmp_cls = bool(compare_var.get())

        def _worker() -> None:
            try:
                results, wall_ms = run_all_8_parallel(
                    clean_copy, strength=s_val, use_processes=False, compare_classic=cmp_cls
                )

                def _update_ui() -> None:
                    state["last_results"] = results
                    state["last_wall_ms"] = wall_ms
                    render_results_figure(clean_copy, results, wall_ms, compare_classic=cmp_cls, fig=fig_img)
                    render_graphs_figure(results, wall_ms, compare_classic=cmp_cls, fig=fig_graph)
                    canvas_img.draw_idle()
                    canvas_graph.draw_idle()
                    status_var.set(
                        f"Ferdig på {wall_ms:.0f} ms (s={s_val:.2f}) | {state['path']}"
                    )
                    _set_busy(False)

                _safe_ui(_update_ui)
            except Exception as exc:
                err_msg = str(exc)
                _safe_ui(lambda: (messagebox.showerror("Feil", err_msg), _set_busy(False)))

        threading.Thread(target=_worker, daemon=True).start()

    def _run_multilevel_async() -> None:
        if state["running"]:
            return
        _set_busy(True)
        status_var.set("Kjører 4 støynivåer (0.05, 0.12, 0.22, 0.32) x 8 støytyper...")
        clean_copy = state["clean"].copy()

        def _worker() -> None:
            try:
                summary = run_multilevel_benchmark(clean_copy, strengths=(0.05, 0.12, 0.22, 0.32), compare_classic=True)

                def _update_ui() -> None:
                    render_multilevel_figure(summary, image_label=state["path"], fig=fig_multi)
                    canvas_multi.draw_idle()
                    notebook.select(tab_multi)
                    status_var.set("Fler-nivå test ferdig!")
                    _set_busy(False)

                _safe_ui(_update_ui)
            except Exception as exc:
                err_msg = str(exc)
                _safe_ui(lambda: (messagebox.showerror("Feil", err_msg), _set_busy(False)))

        threading.Thread(target=_worker, daemon=True).start()

    def _upload_image() -> None:
        path = filedialog.askopenfilename(
            title="Velg bilde",
            filetypes=[("Bilder", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Alle filer", "*.*")],
        )
        if not path:
            return
        try:
            state["clean"] = load_image(path)
            state["path"] = os.path.basename(path)
            _run_async()
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne bilde", str(exc))

    def _save_outputs() -> None:
        if state["last_results"] is None:
            return
        out_dir = filedialog.askdirectory(title="Velg mappe for lagring")
        if not out_dir:
            return
        fig_img.savefig(os.path.join(out_dir, "rof_adaptive_8noise_results.png"), dpi=150)
        fig_graph.savefig(os.path.join(out_dir, "rof_adaptive_8noise_graphs.png"), dpi=150)
        status_var.set(f"Lagret til {out_dir}")

    btn_upload.config(command=_upload_image)
    btn_run.config(command=_run_async)
    btn_multi.config(command=_run_multilevel_async)
    btn_save.config(command=_save_outputs)

    root.after(100, _run_async)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Forbedret Adaptiv ROF GUI & CLI.")
    parser.add_argument("--image", type=str, default=None, help="Sti til bildefil")
    parser.add_argument("--strength", type=float, default=0.12, help="Støystyrke")
    parser.add_argument("--max-dim", type=int, default=1024, help="Maks bildedimensjon")
    parser.add_argument("--no-compare", action="store_true", help="Kun kjør forbedret adaptive (raskest)")
    parser.add_argument("--no-gui", action="store_true", help="Lagre bilder og grafer uten GUI")
    args = parser.parse_args()

    compare_cls = not args.no_compare
    if args.no_gui:
        clean = (
            load_image(args.image, max_dim=args.max_dim)
            if args.image
            else generate_test_image(256, channels=3).astype(np.float32)
        )
        results, wall_ms = run_all_8_parallel(
            clean, strength=args.strength, use_processes=False, compare_classic=compare_cls
        )
        print(f"Total parallel wall time: {wall_ms:.1f} ms")
        for r in results:
            print(
                f"  {r.name:22s} | Noisy: {r.noisy_psnr:5.2f} | "
                f"Classic: {r.classic_psnr:5.2f}/{r.classic_ssim:.3f}/EPI={r.classic_epi:.3f} | Forbedret: {r.improved_psnr:5.2f}/{r.improved_ssim:.3f}/EPI={r.improved_epi:.3f} "
                f"({r.improved_psnr - r.classic_psnr:+6.2f} dB) | "
                f"{r.regime_label:24s} | {r.improved_ms:5.0f} ms"
            )
        fig_img = render_results_figure(clean, results, wall_ms, compare_classic=compare_cls)
        fig_img.savefig("rof_adaptive_8noise_results.png", dpi=150)
        fig_graph = render_graphs_figure(results, wall_ms, compare_classic=compare_cls)
        fig_graph.savefig("rof_adaptive_8noise_graphs.png", dpi=150)
        print("Saved rof_adaptive_8noise_results.png and rof_adaptive_8noise_graphs.png")
    else:
        launch_gui(initial_image_path=args.image, initial_strength=args.strength)


if __name__ == "__main__":
    main()
