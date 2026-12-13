#!/usr/bin/env python3
import csv
import io
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
    })


def eval_heavy_peak_1d(x: np.ndarray) -> np.ndarray:
    num_peaks = 1000
    start, span, sigma = 0.05, 0.15, 1e-4
    inv_sigma = 1.0 / sigma
    norm = 1.0 / (num_peaks * sigma * math.sqrt(2.0 * math.pi))
    centers = np.linspace(start, start + span, num_peaks)
    out = np.zeros_like(x, dtype=float)
    mask = (x >= start - 10.0 * sigma) & (x <= start + span + 10.0 * sigma)
    xm = x[mask]
    if xm.size > 0:
        acc = np.zeros_like(xm)
        for c in centers:
            z = (xm - c) * inv_sigma
            z2 = z * z
            active = z2 < 100.0
            if np.any(active):
                acc[active] += np.exp(-0.5 * z2[active])
        out[mask] = norm * acc
    return out


def plot_gauss_overview(out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.4))

    # --- Panel (a): Reference Gauss-Legendre rule on [-1, 1] (n = 5) ---
    xi_grid = np.linspace(-1.0, 1.0, 400)
    g = lambda t: 1.15 + 0.52 * np.cos(1.7 * t) + 0.28 * np.sin(3.0 * t)
    g_vals = g(xi_grid)

    nodes, weights = np.polynomial.legendre.leggauss(5)
    node_vals = g(nodes)
    nc_nodes = np.linspace(-1.0, 1.0, 5)

    ax1.fill_between(xi_grid, 0.0, g_vals, color="#0072B2", alpha=0.12)
    ax1.plot(xi_grid, g_vals, color="#0072B2", linewidth=1.8, label=r"$g(\xi)$")

    # Show Gauss-Legendre nodes as stems + weight-proportional bars along the axis
    for idx, (xi, wi, gi) in enumerate(zip(nodes, weights, node_vals)):
        ax1.plot([xi, xi], [0.0, gi], color="#D55E00", linestyle=":", linewidth=1.2)
        ax1.scatter(
            [xi], [gi],
            s=40 + 180 * wi,
            color="#D55E00",
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
            label=r"GL nodes $\xi_i$ (size $\propto w_i$)" if idx == 0 else None,
        )
        ax1.text(
            xi, gi + 0.13,
            f"$w_{idx+1}={wi:.2f}$",
            ha="center", va="bottom", fontsize=7.6, color="#8C3B00",
        )

    ax1.scatter(
        nc_nodes, np.full_like(nc_nodes, 0.045),
        marker="^", s=34, facecolors="none", edgecolors="#555555", linewidth=1.1,
        zorder=4, label="Uniform Newton–Cotes",
    )
    ax1.set_xlim(-1.14, 1.14)
    ax1.set_ylim(0.0, 2.55)
    ax1.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1.set_xlabel(r"Reference coordinate $\xi \in [-1, 1]$")
    ax1.set_ylabel(r"$g(\xi)$")
    ax1.set_title("(a) Gauss–Legendre on $[-1, 1]$ ($n = 5$)")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel (b): Composite 1D decomposition (M = 4, n = 4) ---
    a, b, M, n_comp = 0.0, 4.0, 4, 4
    h = (b - a) / M
    x_grid = np.linspace(a, b, 500)
    f_comp = lambda x: 1.1 + 0.65 * np.sin(2.4 * x) * np.exp(-0.12 * x) + 0.25 * np.cos(4.2 * x)
    y_comp = f_comp(x_grid)

    nodes_c, _ = np.polynomial.legendre.leggauss(n_comp)
    panel_colors = ["#0072B2", "#009E73"]
    for k in range(M):
        xl = a + k * h
        xr = xl + h
        mask = (x_grid >= xl) & (x_grid <= xr)
        ax2.fill_between(x_grid[mask], 0.0, y_comp[mask], color=panel_colors[k % 2], alpha=0.13)
        if k > 0:
            ax2.axvline(xl, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
        mid = 0.5 * (xl + xr)
        mapped = mid + 0.5 * h * nodes_c
        ax2.scatter(
            mapped, f_comp(mapped),
            s=30, color="#D55E00", edgecolor="white", linewidth=0.7, zorder=5,
            label=r"Mapped GL nodes ($n=4$/panel)" if k == 0 else None,
        )
        ax2.text(mid, 0.11, f"Panel {k}", ha="center", va="bottom", fontsize=8.0, color="#333333")

    ax2.plot(x_grid, y_comp, color="#0072B2", linewidth=1.8, label=r"$f(x)$")
    ax2.annotate(
        "", xy=(1.0, 2.08), xytext=(2.0, 2.08),
        arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1),
    )
    ax2.text(1.5, 2.14, r"$h = (b-a)/M$", ha="center", va="bottom", fontsize=8.4, color="#222222")
    ax2.set_xlim(a - 0.1, b + 0.1)
    ax2.set_ylim(0.0, 2.55)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticklabels([r"$a=x_0$", r"$x_1$", r"$x_2$", r"$x_3$", r"$b=x_4$"])
    ax2.set_xlabel(r"Physical coordinate $x \in [a, b]$")
    ax2.set_ylabel(r"$f(x)$")
    ax2.set_title(r"(b) Composite 1D ($M = 4$ panels, $n = 4$)")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    # --- Panel (c): Adaptive 1D two-level Gauss-Legendre bisection ---
    f_peak = lambda x: 0.14 + 1.88 * np.exp(-0.5 * ((x - 0.30) / 0.026) ** 2)
    nodes_a, weights_a = np.polynomial.legendre.leggauss(3)

    def eval_panel(l_val: float, r_val: float) -> float:
        mid = 0.5 * (l_val + r_val)
        half = 0.5 * (r_val - l_val)
        return float(half * np.sum(weights_a * f_peak(mid + half * nodes_a)))

    tol = 2e-6
    max_depth = 8
    stack = [(0.0, 1.0, eval_panel(0.0, 1.0), 0)]
    accepted = []
    while stack:
        l_val, r_val, coarse, depth = stack.pop()
        m_val = 0.5 * (l_val + r_val)
        left_v = eval_panel(l_val, m_val)
        right_v = eval_panel(m_val, r_val)
        fine = left_v + right_v
        if abs(fine - coarse) <= tol * (r_val - l_val) or depth >= max_depth:
            accepted.append((l_val, r_val, depth))
        else:
            stack.append((m_val, r_val, right_v, depth + 1))
            stack.append((l_val, m_val, left_v, depth + 1))

    xp = np.linspace(0.0, 1.0, 1200)
    yp = f_peak(xp)
    ax3.fill_between(xp, 0.0, yp, color="#009E73", alpha=0.14)
    ax3.plot(xp, yp, color="#009E73", linewidth=1.8, label="Localized peak $f(x)$")

    max_d_seen = max(d for _, _, d in accepted)
    cmap = plt.cm.YlOrRd
    for l_val, r_val, d in accepted:
        ax3.axvline(l_val, color="#777777", linestyle="-", linewidth=0.55, alpha=0.5)
        bar_col = cmap(0.18 + 0.77 * (d / max(max_d_seen, 1)))
        ax3.barh(
            y=0.048, width=(r_val - l_val), left=l_val, height=0.095,
            color=bar_col, edgecolor="#444444", linewidth=0.35, zorder=4,
        )

    ax3.annotate(
        f"Dense bisection\n(up to depth {max_d_seen})",
        xy=(0.34, 1.28), xytext=(0.54, 1.48),
        arrowprops=dict(arrowstyle="->", color="#8C3B00", lw=1.1),
        fontsize=8.2, color="#8C3B00", fontweight="bold",
    )
    ax3.annotate(
        "Coarse panel\nin flat region",
        xy=(0.76, 0.16), xytext=(0.57, 0.62),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8.1, color="#444444",
    )
    ax3.text(
        0.50, 2.43,
        f"{len(accepted)} accepted panels (bottom bar shaded by depth)",
        ha="center", va="top", fontsize=7.9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.0, 2.55)
    ax3.set_xlabel(r"Physical coordinate $x \in [0, 1]$")
    ax3.set_ylabel(r"$f(x)$")
    ax3.set_title("(c) Adaptive 1D Bisection ($n = 3$)")
    ax3.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle("Gauss–Legendre Quadrature: Reference Rule, Composite Grid, and Adaptive Refinement", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_integrand_profiles(out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.6))

    x_osc = np.linspace(0.0, 20.0, 8000)
    y_osc = np.exp(-0.1 * x_osc) * np.sin(50.0 * x_osc) + np.exp(-0.2 * x_osc) * np.cos(120.0 * x_osc)
    ax1.plot(x_osc, y_osc, color="#0072B2", linewidth=0.75)
    ax1.set_xlabel("x")
    ax1.set_ylabel("f(x)")
    ax1.set_title("1D Oscillatory: osc_1d on [0, 20]")
    ax1.set_ylim(-2.2, 2.35)

    ins1 = ax1.inset_axes([0.46, 0.57, 0.50, 0.38])
    xz1 = np.linspace(0.0, 0.4, 1000)
    yz1 = np.exp(-0.1 * xz1) * np.sin(50.0 * xz1) + np.exp(-0.2 * xz1) * np.cos(120.0 * xz1)
    ins1.plot(xz1, yz1, color="#0072B2", linewidth=1.1)
    ins1.set_title("Zoom [0, 0.4]", fontsize=8.5, pad=2)
    ins1.tick_params(labelsize=7.5)
    ins1.grid(alpha=0.25)

    x_hp = np.concatenate([
        np.linspace(0.0, 0.048, 200),
        np.linspace(0.048, 0.202, 12000),
        np.linspace(0.202, 1.0, 400),
    ])
    y_hp = eval_heavy_peak_1d(x_hp)
    ax2.axvspan(0.05, 0.20, color="#E69F00", alpha=0.18, label="Active 15% [0.05, 0.20]")
    ax2.plot(x_hp, y_hp, color="#D55E00", linewidth=0.9, label="heavy_peak_1d(x)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("f(x)")
    ax2.set_title("1D Imbalanced: heavy_peak_1d (1000 Peaks)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.3, 9.2)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.9)
    ax2.annotate(
        "85% early-return (0.0)",
        xy=(0.40, 0.12),
        xytext=(0.27, 2.4),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        fontsize=8.5,
        color="#444444",
    )

    ins2 = ax2.inset_axes([0.44, 0.50, 0.52, 0.43])
    xz2 = np.linspace(0.1000, 0.1015, 1000)
    yz2 = eval_heavy_peak_1d(xz2)
    ins2.plot(xz2, yz2, color="#D55E00", linewidth=1.1)
    ins2.set_title("Zoom [0.1000, 0.1015]", fontsize=8.5, pad=2)
    ins2.tick_params(labelsize=7.5)
    ins2.set_xticks([0.1000, 0.10075, 0.1015])
    ins2.set_xticklabels(["0.1000", "0.10075", "0.1015"])
    ins2.grid(alpha=0.25)

    grid = np.linspace(0.0, 1.0, 160)
    X, Y = np.meshgrid(grid, grid)
    z_fixed = 0.5
    Z = (np.exp(-X) * np.sin(np.pi * X)) * (np.exp(-Y) * np.sin(np.pi * Y)) * (math.exp(-z_fixed) * math.sin(math.pi * z_fixed))
    im = ax3.imshow(Z, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", aspect="equal")
    ax3.grid(False)
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_title("3D Benchmark: heavy_3d Slice (z = 0.5)")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("f(x, y, 0.5)", fontsize=9.2)

    fig.suptitle("Benchmark Integrand Profiles & Spatial Workload Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_serial(mode: str, func: str, order: int, panels: int) -> float:
    cmd = [
        "./bin/quad_serial",
        "--mode", mode,
        "--func", func,
        "--order", str(order),
        "--panels", str(panels),
        "--repeats", "1",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(res.stdout)))
    return max(float(rows[0]["abs_error"]), 1e-17)


def plot_numerical_convergence(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))

    colors = {2: "#D55E00", 4: "#E69F00", 8: "#0072B2", 16: "#009E73"}
    markers = {2: "o", 4: "s", 8: "^", 16: "D"}

    panels_1d = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
    for order in [2, 4, 8, 16]:
        errs = [run_serial("1d", "osc_1d", order, m) for m in panels_1d]
        ax1.plot(panels_1d, errs, label=f"n = {order} (O(h^{2 * order}))", color=colors[order], marker=markers[order])

    ax1.axhline(2.22e-16, color="#555555", linestyle=":", linewidth=1.3, label="Machine ε (~2.2e-16)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Subintervals (M)")
    ax1.set_ylabel("Absolute Error |Î − I|")
    ax1.set_title("1D Composite Convergence (osc_1d on [0, 20])")
    ax1.set_ylim(5e-18, 10.0)
    ax1.legend(loc="lower left", fontsize=8.5)

    panels_3d = [1, 2, 4, 8, 16, 32]
    for order in [2, 4, 8]:
        errs = [run_serial("3d", "heavy_3d", order, m) for m in panels_3d]
        ax2.plot(panels_3d, errs, label=f"n = {order} ({order}³ = {order**3} pts/cell)", color=colors[order], marker=markers[order])

    ax2.axhline(2.22e-16, color="#555555", linestyle=":", linewidth=1.3, label="Machine ε (~2.2e-16)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(panels_3d)
    ax2.set_xticklabels([str(m) for m in panels_3d])
    ax2.minorticks_off()
    ax2.set_yscale("log")
    ax2.set_xlabel("Panels per Axis (M, total cells = M³)")
    ax2.set_ylabel("Absolute Error |Î − I|")
    ax2.set_title("3D Tensor-Product Convergence (heavy_3d on [0, 1]³)")
    ax2.set_ylim(5e-18, 2e-1)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Numerical Validation: Composite Gauss–Legendre Convergence to Machine Precision", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_serial_profiling_table(baseline_csv: Path, out_md: Path) -> None:
    df = pd.read_csv(baseline_csv)
    agg = (
        df.groupby(["mode", "func", "order", "panels"], as_index=False, sort=False)
        .agg(
            t_nodes_us=("t_nodes_s", lambda s: s.mean() * 1e6),
            t_eval_mean=("t_eval_s", "mean"),
            t_eval_std=("t_eval_s", "std"),
            t_total_mean=("t_total_s", "mean"),
            max_err=("abs_error", "max"),
        )
    )
    lines = [
        "# Serial Profiling Breakdown (Phase 1 vs Phase 2)",
        "",
        "Source: `results/serial_baseline.csv` (`hpc3-c06-n01`, Intel Xeon E5-2650 v3, 5 repeats per workload).",
        "",
        "| Mode | Integrand | Order (n) | Panels (M) | Phase 1: `t_nodes` (µs) | Phase 2: `t_eval` (s) | Phase 1 Share (%) | Phase 2 Share (%) | Max Abs Error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in agg.iterrows():
        p1_pct = (r["t_nodes_us"] * 1e-6 / r["t_total_mean"]) * 100.0
        p2_pct = 100.0 - p1_pct
        lines.append(
            f"| `{r['mode']}` | `{r['func']}` | {int(r['order'])} | {int(r['panels']):,} | "
            f"{r['t_nodes_us']:.1f} µs | {r['t_eval_mean']:.3f} ± {r['t_eval_std']:.4f} | "
            f"{p1_pct:.6f}% | {p2_pct:.6f}% | {r['max_err']:.2e} |"
        )
    lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_style()
    plots_dir = Path("results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    p0 = plots_dir / "00_gauss_quadrature_overview.png"
    p1 = plots_dir / "00a_integrand_profiles.png"
    p2 = plots_dir / "00b_numerical_convergence.png"
    tbl = Path("results/tables/serial_profiling_table.md")

    plot_gauss_overview(p0)
    plot_integrand_profiles(p1)
    plot_numerical_convergence(p2)
    write_serial_profiling_table(Path("results/serial_baseline.csv"), tbl)

    print(f"Generated:\n  + {p0}\n  + {p1}\n  + {p2}\n  + {tbl}")


if __name__ == "__main__":
    main()
