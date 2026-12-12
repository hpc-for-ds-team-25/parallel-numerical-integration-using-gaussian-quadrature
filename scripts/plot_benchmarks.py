#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "small": "#0072B2",
    "medium": "#E69F00",
    "large": "#D55E00",
    "1d": "#009E73",
    "cyclic": "#CC79A7",
    "mpi_pack": "#0072B2",
    "mpi_scatter": "#D55E00",
    "omp": "#009E73",
    "hybrid": "#CC79A7",
    "block": "#D55E00",
    "fine": "#56B4E9",
    "mw": "#009E73",
    "gray": "#555555",
}

DATASET_SPECS = [
    ("3d", "heavy_3d", 126, "3D Small (M=126)", PALETTE["small"], "o"),
    ("3d", "heavy_3d", 160, "3D Medium (M=160)", PALETTE["medium"], "s"),
    ("3d", "heavy_3d", 200, "3D Large (M=200)", PALETTE["large"], "^"),
    ("1d", "osc_1d", 250000000, "1D osc_1d (M=250M)", PALETTE["1d"], "D"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.9,
        "lines.markersize": 5.8,
    })


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    df["P"] = df["ranks"] * df["threads"]
    return df


def aggregate_runs(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    agg = (
        df.groupby(group_cols, as_index=False)
        .agg(
            n=("t_total_s", "count"),
            t_mean=("t_total_s", "mean"),
            t_std=("t_total_s", "std"),
            t_eval_mean=("t_eval_s", "mean"),
            t_nodes_mean=("t_nodes_s", "mean"),
            max_err=("abs_error", "max"),
        )
    )
    agg["t_std"] = agg["t_std"].fillna(0.0)
    return agg


def compute_strong_metrics(sub: pd.DataFrame, base_p: int | None = None) -> pd.DataFrame:
    sub = sub.sort_values("P").copy()
    if base_p is None:
        base_row = sub.iloc[0]
        base_p = int(base_row["P"])
    else:
        matches = sub[sub["P"] == base_p]
        if matches.empty:
            base_row = sub.iloc[0]
            base_p = int(base_row["P"])
        else:
            base_row = matches.iloc[0]

    t_base = float(base_row["t_mean"])
    s_base = float(base_row["t_std"])
    rel_base = s_base / t_base if t_base > 0 else 0.0

    sub["speedup"] = (base_p * t_base) / sub["t_mean"]
    rel_p = np.where(sub["t_mean"] > 0, sub["t_std"] / sub["t_mean"], 0.0)
    sub["speedup_std"] = sub["speedup"] * np.sqrt(rel_base**2 + rel_p**2)
    sub["efficiency"] = sub["speedup"] / sub["P"]
    sub["efficiency_std"] = sub["speedup_std"] / sub["P"]
    return sub


def format_log2_xticks(ax: plt.Axes, ps: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.minorticks_off()


def format_log_seconds_yaxis(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ymin, ymax = ax.get_ylim()
    candidates = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    ticks = [t for t in candidates if ymin * 0.9 <= t <= ymax * 1.1]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()


def plot_strong_suite(
    df: pd.DataFrame,
    impl_main: str,
    impl_cyclic: str | None,
    title: str,
    out_path: Path,
    base_p: int,
    relative_label: bool = False,
) -> list[str]:
    agg = aggregate_runs(df, ["impl", "mode", "func", "panels", "P"])
    ps = sorted(agg[agg["impl"] == impl_main]["P"].unique().tolist())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax_t, ax_s, ax_e = axes

    table_lines = [f"### {title}\n"]
    table_lines.append("| Dataset | Impl | P | Time (s) | Speedup | Efficiency (%) | Max Abs Error |")
    table_lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")

    for mode, func, panels, label, color, marker in DATASET_SPECS:
        sub = agg[
            (agg["impl"] == impl_main)
            & (agg["mode"] == mode)
            & (agg["func"] == func)
            & (agg["panels"] == panels)
        ]
        if sub.empty:
            continue
        m = compute_strong_metrics(sub, base_p=base_p)
        ax_t.errorbar(m["P"], m["t_mean"], yerr=m["t_std"], label=label, color=color, marker=marker, capsize=3)
        ax_s.errorbar(m["P"], m["speedup"], yerr=m["speedup_std"], label=label, color=color, marker=marker, capsize=3)
        ax_e.errorbar(m["P"], m["efficiency"] * 100, yerr=m["efficiency_std"] * 100, label=label, color=color, marker=marker, capsize=3)

        for _, r in m.iterrows():
            table_lines.append(
                f"| {label} | `{impl_main}` | {int(r['P'])} | "
                f"{r['t_mean']:.3f} ± {r['t_std']:.4f} | "
                f"{r['speedup']:.2f}× | {r['efficiency'] * 100:.1f}% | {r['max_err']:.2e} |"
            )

    if impl_cyclic is not None:
        sub_c = agg[(agg["impl"] == impl_cyclic) & (agg["mode"] == "3d") & (agg["panels"] == 160)]
        if not sub_c.empty:
            mc = compute_strong_metrics(sub_c, base_p=base_p)
            lbl = "3D Medium Cyclic (M=160)"
            ax_t.errorbar(mc["P"], mc["t_mean"], yerr=mc["t_std"], label=lbl, color=PALETTE["cyclic"], marker="v", linestyle="--", capsize=3)
            ax_s.errorbar(mc["P"], mc["speedup"], yerr=mc["speedup_std"], label=lbl, color=PALETTE["cyclic"], marker="v", linestyle="--", capsize=3)
            ax_e.errorbar(mc["P"], mc["efficiency"] * 100, yerr=mc["efficiency_std"] * 100, label=lbl, color=PALETTE["cyclic"], marker="v", linestyle="--", capsize=3)

    format_log_seconds_yaxis(ax_t)
    format_log2_xticks(ax_t, ps)
    ax_t.set_xlabel("Cores (P)")
    ax_t.set_ylabel("Execution Time (s, log scale)")
    ax_t.set_title("Execution Time")

    p_line = np.array([min(ps), max(ps)], dtype=float)
    ax_s.plot(p_line, p_line, color=PALETTE["gray"], linestyle="--", linewidth=1.3, label="Ideal (S = P)")
    ax_s.set_xticks([p for p in ps if p in (1, 4, 8, 16, 32, 64) and not (base_p == 1 and p == 4)])
    ax_s.set_xlim(0, max(ps) * 1.05)
    ax_s.set_ylim(0, max(ps) * 1.05)
    ax_s.set_xlabel("Cores (P)")
    ax_s.set_ylabel(f"Relative Speedup (base P={base_p})" if relative_label else "Speedup S(P)")
    ax_s.set_title("Relative Speedup" if relative_label else "Strong Speedup")

    h_ideal = ax_e.axhline(100.0, color=PALETTE["gray"], linestyle="--", linewidth=1.2, label="Ideal (100%)")
    h_thresh = ax_e.axhline(70.0, color="#B22222", linestyle=":", linewidth=1.5, label="Threshold (70%)")
    format_log2_xticks(ax_e, ps)
    ax_e.set_ylim(0, 118)
    ax_e.set_xlabel("Cores (P)")
    ax_e.set_ylabel(f"Relative Efficiency (%, base P={base_p})" if relative_label else "Parallel Efficiency (%)")
    ax_e.set_title("Relative Efficiency" if relative_label else "Parallel Efficiency")

    handles, labels = ax_s.get_legend_handles_labels()
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=min(len(labels), 6), frameon=False)
    ax_e.legend(handles=[h_ideal, h_thresh], loc="lower left", fontsize=8.8, frameon=True, framealpha=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_pack_vs_scatter(df_pack: pd.DataFrame, df_scat: pd.DataFrame, out_path: Path) -> list[str]:
    agg_p = aggregate_runs(df_pack[df_pack["impl"] == "mpi_block"], ["mode", "func", "panels", "P"])
    agg_s = aggregate_runs(df_scat[df_scat["impl"] == "mpi_block"], ["mode", "func", "panels", "P"])
    ps = [4, 8, 16, 32, 64]

    fig, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(12.5, 4.7))

    table_lines = ["### Placement Comparison: Pure MPI `pack:excl` vs `scatter:excl` (P = 4..64)\n"]
    table_lines.append("| Dataset | P | Pack Time (s) | Scatter Time (s) | Pack Rel. Eff. (base P=4) | Scatter Rel. Eff. (base P=4) |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")

    for mode, func, panels, label, color, marker in DATASET_SPECS[:3]:
        sp = compute_strong_metrics(agg_p[(agg_p["mode"] == mode) & (agg_p["panels"] == panels) & (agg_p["P"].isin(ps))], base_p=4)
        ss = compute_strong_metrics(agg_s[(agg_s["mode"] == mode) & (agg_s["panels"] == panels) & (agg_s["P"].isin(ps))], base_p=4)

        ax_t.errorbar(sp["P"], sp["t_mean"], yerr=sp["t_std"], color=color, marker=marker, linestyle="-", capsize=3, label=f"{label} — pack")
        ax_t.errorbar(ss["P"], ss["t_mean"], yerr=ss["t_std"], color=color, marker=marker, linestyle="--", capsize=3, alpha=0.85, label=f"{label} — scatter")

        ax_e.errorbar(sp["P"], sp["efficiency"] * 100, yerr=sp["efficiency_std"] * 100, color=color, marker=marker, linestyle="-", capsize=3, label=f"{label} — pack")
        ax_e.errorbar(ss["P"], ss["efficiency"] * 100, yerr=ss["efficiency_std"] * 100, color=color, marker=marker, linestyle="--", capsize=3, alpha=0.85, label=f"{label} — scatter")

        merged = pd.merge(sp, ss, on="P", suffixes=("_pack", "_scat"))
        for _, r in merged.iterrows():
            table_lines.append(
                f"| {label} | {int(r['P'])} | {r['t_mean_pack']:.3f} ± {r['t_std_pack']:.4f} | "
                f"{r['t_mean_scat']:.3f} ± {r['t_std_scat']:.4f} | "
                f"{r['efficiency_pack'] * 100:.1f}% | {r['efficiency_scat'] * 100:.1f}% |"
            )

    format_log_seconds_yaxis(ax_t)
    format_log2_xticks(ax_t, ps)
    ax_t.set_xlabel("Cores (P)")
    ax_t.set_ylabel("Execution Time (s, log scale)")
    ax_t.set_title("Wall-Clock Time (solid = pack, dashed = scatter)")

    h_ideal = ax_e.axhline(100.0, color=PALETTE["gray"], linestyle="--", linewidth=1.2, label="Ideal (100%)")
    h_thresh = ax_e.axhline(70.0, color="#B22222", linestyle=":", linewidth=1.5, label="Threshold (70%)")
    format_log2_xticks(ax_e, ps)
    ax_e.set_ylim(50, 112)
    ax_e.set_xlabel("Cores (P)")
    ax_e.set_ylabel("Relative Efficiency from P=4 (%)")
    ax_e.set_title("Scaling Stability (Relative Efficiency from P=4)")
    ax_e.legend(handles=[h_ideal, h_thresh], fontsize=8.8, loc="lower left", frameon=True, framealpha=0.9)

    handles, labels = ax_t.get_legend_handles_labels()
    fig.suptitle("Pure MPI Placement Strategy: Single-Node (pack:excl) vs Multi-Node (scatter:excl)", fontsize=12.5, fontweight="bold", y=1.04)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_omp_schedules_and_kahan(
    df_omp: pd.DataFrame,
    sched_dfs: dict[str, pd.DataFrame],
    out_path: Path,
) -> list[str]:
    fig, (ax_sched, ax_err) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    table_lines = ["### OpenMP Scheduling (3D Medium M=160) & Kahan Accuracy (1D osc_1d M=250M)\n"]

    ts = [16, 32, 64]
    series: list[tuple[str, pd.DataFrame, str]] = []
    omp_block_160 = aggregate_runs(
        df_omp[(df_omp["impl"] == "omp_block") & (df_omp["mode"] == "3d") & (df_omp["panels"] == 160) & (df_omp["P"].isin(ts))],
        ["P"],
    )
    if not omp_block_160.empty:
        series.append(("omp_block (Kahan)", omp_block_160, PALETTE["small"]))

    sched_colors = {
        "static": PALETTE["medium"],
        "dynamic,256": PALETTE["1d"],
        "guided,64": PALETTE["cyclic"],
    }
    for sched_label, sdf in sched_dfs.items():
        agg_s = aggregate_runs(sdf[sdf["P"].isin(ts)], ["P"])
        if not agg_s.empty:
            series.append((f"omp_fine ({sched_label})", agg_s, sched_colors.get(sched_label, PALETTE["gray"])))

    x = np.arange(len(ts))
    width = 0.8 / max(len(series), 1)
    table_lines.append("| Strategy / Schedule | T=16 Time (s) | T=32 Time (s) | T=64 Time (s) | Max Abs Error |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: |")

    for idx, (lbl, sdf, col) in enumerate(series):
        sdf = sdf.set_index("P").reindex(ts)
        offset = (idx - (len(series) - 1) / 2.0) * width
        ax_sched.bar(x + offset, sdf["t_mean"], width=width, yerr=sdf["t_std"], capsize=3, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        vals = [f"{sdf.loc[t, 't_mean']:.3f} ± {sdf.loc[t, 't_std']:.4f}" for t in ts]
        table_lines.append(f"| {lbl} | {vals[0]} | {vals[1]} | {vals[2]} | {sdf['max_err'].max():.2e} |")

    ax_sched.set_xticks(x)
    ax_sched.set_xticklabels([f"T = {t}" for t in ts])
    ax_sched.set_ylabel("Execution Time (s)")
    ax_sched.set_title("OpenMP Schedule Comparison (3D Medium, M=160)")
    ax_sched.legend(fontsize=8.5)

    osc = df_omp[(df_omp["mode"] == "1d") & (df_omp["func"] == "osc_1d")]
    agg_err = osc.groupby(["impl", "P"], as_index=False).agg(
        err_mean=("abs_error", "mean"),
        err_max=("abs_error", "max"),
    )
    ps = sorted(agg_err["P"].unique().tolist())
    for impl, lbl, col, marker in [
        ("omp_block", "omp_block (Kahan per thread)", PALETTE["small"], "o"),
        ("omp_fine", "omp_fine (OpenMP reduction, no Kahan)", PALETTE["large"], "s"),
    ]:
        sub = agg_err[agg_err["impl"] == impl].sort_values("P")
        if not sub.empty:
            ax_err.plot(sub["P"], sub["err_max"], label=lbl, color=col, marker=marker)

    ax_err.set_yscale("log")
    ax_err.set_yticks([2e-16, 5e-16, 1e-15, 2e-15, 5e-15])
    ax_err.set_yticklabels(["2e-16", "5e-16", "1e-15", "2e-15", "5e-15"])
    format_log2_xticks(ax_err, ps)
    ax_err.set_xlabel("Threads (T)")
    ax_err.set_ylabel("Max Absolute Error")
    ax_err.set_title("Kahan Compensation Impact (1D osc_1d, M=250M)")
    ax_err.legend(fontsize=8.5)

    fig.suptitle("OpenMP Fine-Grain Schedules & Numerical Stability", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_hybrid_splits(df_splits: pd.DataFrame, out_path: Path) -> list[str]:
    agg = aggregate_runs(df_splits[df_splits["impl"] == "hybrid_block"], ["mode", "func", "panels", "ranks", "threads"])
    splits = [(4, 16), (8, 8), (16, 4), (32, 2), (64, 1)]
    split_labels = [f"{r}×{t}" for r, t in splits]

    specs = [
        ("3d", "heavy_3d", 160, "3D Medium (M=160)", PALETTE["medium"]),
        ("3d", "heavy_3d", 200, "3D Large (M=200)", PALETTE["large"]),
        ("1d", "osc_1d", 250000000, "1D osc_1d (M=250M)", PALETTE["1d"]),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    x = np.arange(len(splits))
    width = 0.25

    table_lines = ["### Hybrid MPI + OpenMP Split Comparison at Fixed P = 64 (4 Nodes, `scatter:excl`)\n"]
    table_lines.append("| Dataset | 4×16 | 8×8 | 16×4 | 32×2 | 64×1 |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")

    for idx, (mode, func, panels, label, color) in enumerate(specs):
        sub = agg[(agg["mode"] == mode) & (agg["func"] == func) & (agg["panels"] == panels)]
        means, stds, cells = [], [], []
        for r, t in splits:
            row = sub[(sub["ranks"] == r) & (sub["threads"] == t)]
            if row.empty:
                means.append(np.nan)
                stds.append(0.0)
                cells.append("—")
            else:
                m = float(row["t_mean"].iloc[0])
                s = float(row["t_std"].iloc[0])
                means.append(m)
                stds.append(s)
                cells.append(f"{m:.3f} ± {s:.4f} s")
        offset = (idx - 1) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=3, label=label, color=color, edgecolor="black", linewidth=0.5)
        table_lines.append(f"| {label} | " + " | ".join(cells) + " |")

    ax.set_xticks(x)
    ax.set_xticklabels(split_labels)
    ax.set_xlabel("Hybrid Configuration (MPI Ranks R × OpenMP Threads T, total P = 64)")
    ax.set_ylabel("Execution Time (s)")
    ax.set_title("Hybrid MPI + OpenMP Rank×Thread Split Trade-off at P = 64")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_paradigm_comparison(
    df_mpi_pack: pd.DataFrame | None,
    df_mpi_scat: pd.DataFrame | None,
    df_omp: pd.DataFrame | None,
    df_hybrid: pd.DataFrame | None,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))
    targets = [
        ("3d", "heavy_3d", 200, "3D Large (heavy_3d, M=200)"),
        ("1d", "osc_1d", 250000000, "1D Strong (osc_1d, M=250M)"),
    ]
    sources = [
        (df_mpi_pack, "mpi_block", "Pure MPI (pack:excl)", PALETTE["mpi_pack"], "o", "-"),
        (df_mpi_scat, "mpi_block", "Pure MPI (scatter:excl)", PALETTE["mpi_scatter"], "s", "--"),
        (df_omp, "omp_block", "Pure OpenMP (pack:excl)", PALETTE["omp"], "^", "-"),
        (df_hybrid, "hybrid_block", "Hybrid 4×T (scatter:excl)", PALETTE["hybrid"], "D", "-."),
    ]
    all_ps: set[int] = set()

    for ax, (mode, func, panels, title) in zip(axes, targets):
        for df, impl, lbl, col, marker, ls in sources:
            if df is None:
                continue
            sub = df[(df["impl"] == impl) & (df["mode"] == mode) & (df["func"] == func) & (df["panels"] == panels)]
            if sub.empty:
                continue
            agg = aggregate_runs(sub, ["P"]).sort_values("P")
            all_ps.update(agg["P"].astype(int).tolist())
            ax.errorbar(agg["P"], agg["t_mean"], yerr=agg["t_std"], label=lbl, color=col, marker=marker, linestyle=ls, capsize=3)

        format_log_seconds_yaxis(ax)
        format_log2_xticks(ax, sorted(all_ps))
        ax.set_xlabel("Cores (P)")
        ax.set_ylabel("Execution Time (s, log scale)")
        ax.set_title(title)
        ax.legend(fontsize=8.8)

    fig.suptitle("Paradigm Comparison: Pure MPI vs Pure OpenMP vs Hybrid MPI + OpenMP", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_weak_scaling(df_weak: pd.DataFrame, out_path: Path) -> list[str]:
    agg = aggregate_runs(df_weak, ["impl", "panels", "P"])
    ps = sorted(agg[agg["impl"] != "serial"]["P"].unique().tolist())

    fig, (ax_t, ax_s, ax_e) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    table_lines = ["### Weak Scaling (`osc_1d`, 20M Panels/Core, 4 Nodes `scatter:excl`)\n"]
    table_lines.append("| Impl | P | Total Panels | Time (s) | Scaled Speedup | Weak Efficiency (%) | Max Abs Error |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for impl, lbl, col, marker in [
        ("mpi_block", "Pure MPI (block)", PALETTE["mpi_pack"], "o"),
        ("hybrid_block", "Hybrid MPI+OpenMP (block)", PALETTE["hybrid"], "s"),
    ]:
        sub = agg[agg["impl"] == impl].sort_values("P").copy()
        if sub.empty:
            continue
        t1 = float(sub.iloc[0]["t_mean"])
        s1 = float(sub.iloc[0]["t_std"])
        rel1 = s1 / t1 if t1 > 0 else 0.0

        sub["eff"] = t1 / sub["t_mean"]
        rel_p = np.where(sub["t_mean"] > 0, sub["t_std"] / sub["t_mean"], 0.0)
        sub["eff_std"] = sub["eff"] * np.sqrt(rel1**2 + rel_p**2)
        sub["scaled_s"] = sub["P"] * sub["eff"]
        sub["scaled_s_std"] = sub["P"] * sub["eff_std"]

        ax_t.errorbar(sub["P"], sub["t_mean"], yerr=sub["t_std"], label=lbl, color=col, marker=marker, capsize=3)
        ax_s.errorbar(sub["P"], sub["scaled_s"], yerr=sub["scaled_s_std"], label=lbl, color=col, marker=marker, capsize=3)
        ax_e.errorbar(sub["P"], sub["eff"] * 100, yerr=sub["eff_std"] * 100, label=lbl, color=col, marker=marker, capsize=3)

        for _, r in sub.iterrows():
            table_lines.append(
                f"| `{impl}` | {int(r['P'])} | {int(r['panels']):,} | "
                f"{r['t_mean']:.3f} ± {r['t_std']:.4f} | "
                f"{r['scaled_s']:.2f}× | {r['eff'] * 100:.1f}% | {r['max_err']:.2e} |"
            )

    p_line = np.array(ps, dtype=float)
    format_log2_xticks(ax_t, ps)
    ax_t.set_ylim(bottom=0)
    ax_t.set_xlabel("Cores (P)")
    ax_t.set_ylabel("Execution Time (s)")
    ax_t.set_title("Execution Time (Ideal = Flat)")
    ax_t.legend()

    ax_s.plot([min(ps), max(ps)], [min(ps), max(ps)], color=PALETTE["gray"], linestyle="--", linewidth=1.3, label="Ideal (Gustafson)")
    ax_s.set_xticks([p for p in ps if p in (1, 8, 16, 32, 64)])
    ax_s.set_xlim(0, max(ps) * 1.05)
    ax_s.set_ylim(0, max(ps) * 1.05)
    ax_s.set_xlabel("Cores (P)")
    ax_s.set_ylabel("Scaled Speedup P · T(1)/T(P)")
    ax_s.set_title("Scaled Speedup")
    ax_s.legend()

    ax_e.axhline(100.0, color=PALETTE["gray"], linestyle="--", linewidth=1.2, label="Ideal (100%)")
    ax_e.axhline(70.0, color="#B22222", linestyle=":", linewidth=1.5, label="Threshold (70%)")
    format_log2_xticks(ax_e, ps)
    ax_e.set_ylim(0, 118)
    ax_e.set_xlabel("Cores (P)")
    ax_e.set_ylabel("Weak Efficiency T(1)/T(P) (%)")
    ax_e.set_title("Weak Efficiency")
    ax_e.legend(loc="lower left")

    fig.suptitle("Weak Scalability Analysis (1D osc_1d, 20M Panels/Core, order=8)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_load_balancing_1d(results_dir: Path, out_path: Path) -> list[str]:
    base_df = load_csv(results_dir / "lb_1d.csv")
    if base_df is None:
        return []

    frames = []
    df_serial = base_df[base_df["impl"] == "serial"]
    t_serial = float(df_serial["t_total_s"].mean()) if not df_serial.empty else np.nan

    for impl in ["mpi_block", "mpi_cyclic", "omp_block", "omp_cyclic", "hybrid_block", "hybrid_cyclic"]:
        sub = base_df[base_df["impl"] == impl].copy()
        if not sub.empty:
            sub["label"] = impl
            frames.append(sub)

    for fn, suffix in [("lb_1d_fine_dynamic1024.csv", "dyn,1024"), ("lb_1d_fine_guided64.csv", "guided,64")]:
        extra = load_csv(results_dir / fn)
        if extra is not None:
            extra = extra.copy()
            extra["label"] = extra["impl"] + f" ({suffix})"
            frames.append(extra)

    combined = pd.concat(frames, ignore_index=True)
    agg = aggregate_runs(combined, ["label", "P"])

    order = [
        "mpi_block", "mpi_cyclic",
        "omp_block", "omp_cyclic", "omp_fine (dyn,1024)", "omp_fine (guided,64)",
        "hybrid_block", "hybrid_cyclic", "hybrid_fine (dyn,1024)",
    ]
    labels = [lbl for lbl in order if lbl in agg["label"].unique()]

    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    x = np.arange(len(labels))
    width = 0.36

    table_lines = [f"### Load Balancing — Imbalanced 1D Composite (`heavy_peak_1d`, M=30M, $T_s$ = {t_serial:.2f} s)\n"]
    table_lines.append("| Strategy | P=16 Time (s) | P=16 Speedup | P=64 Time (s) | P=64 Speedup | Max Abs Error |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")

    for idx, (p, col) in enumerate([(16, PALETTE["small"]), (64, PALETTE["1d"])]):
        sub = agg[agg["P"] == p].set_index("label").reindex(labels)
        offset = (idx - 0.5) * width
        ax_t.bar(x + offset, sub["t_mean"], width=width, yerr=sub["t_std"], capsize=3, label=f"P = {p}", color=col, edgecolor="black", linewidth=0.5)
        speedup = t_serial / sub["t_mean"]
        ax_s.bar(x + offset, speedup, width=width, label=f"P = {p}", color=col, edgecolor="black", linewidth=0.5)

    for lbl in labels:
        r16 = agg[(agg["label"] == lbl) & (agg["P"] == 16)]
        r64 = agg[(agg["label"] == lbl) & (agg["P"] == 64)]
        t16 = f"{r16['t_mean'].iloc[0]:.3f} ± {r16['t_std'].iloc[0]:.4f}" if not r16.empty else "—"
        s16 = f"{t_serial / r16['t_mean'].iloc[0]:.2f}×" if not r16.empty else "—"
        t64 = f"{r64['t_mean'].iloc[0]:.3f} ± {r64['t_std'].iloc[0]:.4f}" if not r64.empty else "—"
        s64 = f"{t_serial / r64['t_mean'].iloc[0]:.2f}×" if not r64.empty else "—"
        err = agg[agg["label"] == lbl]["max_err"].max()
        table_lines.append(f"| `{lbl}` | {t16} | {s16} | {t64} | {s64} | {err:.2e} |")

    for ax, ylabel, subtitle in [
        (ax_t, "Execution Time (s)", "Execution Time (Lower is Better)"),
        (ax_s, "Speedup vs Serial", "Speedup over Serial Baseline"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.legend()

    ax_s.axhline(16.0, color=PALETTE["small"], linestyle=":", linewidth=1.2, alpha=0.7)
    ax_s.axhline(64.0, color=PALETTE["1d"], linestyle=":", linewidth=1.2, alpha=0.7)

    fig.suptitle("Load Balancing on Imbalanced 1D Composite (heavy_peak_1d, M=30M, order=8)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    table_lines.append("")
    return table_lines


def plot_load_balancing_adaptive(results_dir: Path, out_path: Path) -> list[str]:
    base_df = load_csv(results_dir / "lb_adaptive.csv")
    if base_df is None:
        return []

    df_serial = base_df[base_df["impl"] == "serial"]
    t_serial = float(df_serial["t_total_s"].mean()) if not df_serial.empty else np.nan

    frames = []
    for impl in ["mpi_block", "mpi_cyclic", "omp_block", "omp_cyclic", "hybrid_block", "hybrid_cyclic"]:
        sub = base_df[base_df["impl"] == impl].copy()
        if not sub.empty:
            sub["label"] = impl
            frames.append(sub)

    fine_df = load_csv(results_dir / "lb_adaptive_fine_dynamic1.csv")
    if fine_df is not None:
        fine_df = fine_df.copy()
        fine_df["label"] = fine_df["impl"] + " (dyn,1)"
        frames.append(fine_df)

    budgets = [16, 64, 256, 1000000]
    mw_frames = []
    for b in budgets:
        bdf = load_csv(results_dir / f"lb_adaptive_mw_b{b}.csv")
        if bdf is not None:
            bdf = bdf.copy()
            bdf["budget"] = b
            bdf["label"] = f"mpi_mw (B={b})" if b < 1000000 else "mpi_mw (B=1e6)"
            mw_frames.append(bdf)
            frames.append(bdf)

    combined = pd.concat(frames, ignore_index=True)
    agg = aggregate_runs(combined, ["label", "P"])

    fig, (ax_bar, ax_bud) = plt.subplots(1, 2, figsize=(15.0, 5.2))

    order = [
        "mpi_block", "mpi_cyclic", "omp_block", "omp_fine (dyn,1)",
        "hybrid_block", "hybrid_fine (dyn,1)",
        "mpi_mw (B=16)", "mpi_mw (B=64)", "mpi_mw (B=256)", "mpi_mw (B=1e6)",
    ]
    labels = [lbl for lbl in order if lbl in agg["label"].unique()]
    x = np.arange(len(labels))
    width = 0.36

    for idx, (p, col) in enumerate([(16, PALETTE["small"]), (64, PALETTE["1d"])]):
        sub = agg[agg["P"] == p].set_index("label").reindex(labels)
        offset = (idx - 0.5) * width
        ax_bar.bar(x + offset, sub["t_mean"], width=width, yerr=sub["t_std"], capsize=3, label=f"P = {p}", color=col, edgecolor="black", linewidth=0.5)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.6)
    ax_bar.set_ylabel("Execution Time (s)")
    ax_bar.set_title("All Strategies Comparison (Lower is Better)")
    ax_bar.legend()

    if mw_frames:
        mw_all = pd.concat(mw_frames, ignore_index=True)
        agg_mw = aggregate_runs(mw_all, ["budget", "P"])
        for p, col, marker in [(16, PALETTE["small"], "o"), (64, PALETTE["1d"], "s")]:
            sub = agg_mw[agg_mw["P"] == p].sort_values("budget")
            if not sub.empty:
                ax_bud.errorbar(sub["budget"], sub["t_mean"], yerr=sub["t_std"], label=f"mpi_mw (P={p})", color=col, marker=marker, capsize=3)
            ref = agg[(agg["label"] == "mpi_cyclic") & (agg["P"] == p)]
            if not ref.empty:
                ax_bud.axhline(float(ref["t_mean"].iloc[0]), color=col, linestyle="--", linewidth=1.2, alpha=0.75, label=f"mpi_cyclic ref (P={p})")

        ax_bud.set_xscale("log")
        ax_bud.set_xticks(budgets)
        ax_bud.set_xticklabels(["16", "64", "256", "10⁶"])
        ax_bud.set_xlabel("Worker Local Step Budget (B)")
        ax_bud.set_ylabel("Execution Time (s)")
        ax_bud.set_title("Master–Worker Local Budget Trade-off")
        ax_bud.legend(fontsize=8.5)

    table_lines = [f"### Load Balancing — Deep-Tree Adaptive 1D (`heavy_peak_1d`, M=64, order=1, tol=1e-10, $T_s$ = {t_serial:.2f} s)\n"]
    table_lines.append("| Strategy | P=16 Time (s) | P=16 Speedup | P=64 Time (s) | P=64 Speedup | Max Abs Error |")
    table_lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for lbl in agg["label"].unique():
        r16 = agg[(agg["label"] == lbl) & (agg["P"] == 16)]
        r64 = agg[(agg["label"] == lbl) & (agg["P"] == 64)]
        t16 = f"{r16['t_mean'].iloc[0]:.3f} ± {r16['t_std'].iloc[0]:.4f}" if not r16.empty else "—"
        s16 = f"{t_serial / r16['t_mean'].iloc[0]:.2f}×" if not r16.empty else "—"
        t64 = f"{r64['t_mean'].iloc[0]:.3f} ± {r64['t_std'].iloc[0]:.4f}" if not r64.empty else "—"
        s64 = f"{t_serial / r64['t_mean'].iloc[0]:.2f}×" if not r64.empty else "—"
        err = agg[agg["label"] == lbl]["max_err"].max()
        table_lines.append(f"| `{lbl}` | {t16} | {s16} | {t64} | {s64} | {err:.2e} |")
    table_lines.append("")

    fig.suptitle("Adaptive Quadrature Load Balancing & Master–Worker Local Budget (heavy_peak_1d, M=64)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return table_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots and summary tables.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plots"))
    parser.add_argument("--tables-out", type=Path, default=Path("results/tables/summary_tables.md"))
    args = parser.parse_args()

    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tables_out.parent.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    skipped: list[str] = []
    md_sections: list[str] = ["# Benchmark Summary Tables\n"]

    df_mpi_pack = load_csv(args.results_dir / "strong_mpi_pack.csv")
    df_mpi_scat = load_csv(args.results_dir / "strong_mpi_scatter.csv")
    df_omp = load_csv(args.results_dir / "strong_omp_pack.csv")
    df_hybrid = load_csv(args.results_dir / "strong_hybrid.csv")
    df_splits = load_csv(args.results_dir / "hybrid_splits_p64.csv")
    df_weak = load_csv(args.results_dir / "weak_scaling.csv")

    if df_mpi_pack is not None:
        out = args.out_dir / "01_strong_mpi_pack.png"
        md_sections.extend(plot_strong_suite(
            df_mpi_pack, "mpi_block", "mpi_cyclic",
            "Strong Scaling — Pure MPI Single-Node (place=pack:excl)",
            out, base_p=1, relative_label=False,
        ))
        generated.append(out)
    else:
        skipped.append("01_strong_mpi_pack.png (missing strong_mpi_pack.csv)")

    if df_mpi_scat is not None:
        out = args.out_dir / "02_strong_mpi_scatter.png"
        md_sections.extend(plot_strong_suite(
            df_mpi_scat, "mpi_block", "mpi_cyclic",
            "Strong Scaling — Pure MPI Multi-Node (4 Nodes, place=scatter:excl)",
            out, base_p=4, relative_label=True,
        ))
        generated.append(out)
    else:
        skipped.append("02_strong_mpi_scatter.png (missing strong_mpi_scatter.csv)")

    if df_omp is not None:
        out = args.out_dir / "03_strong_omp_pack.png"
        md_sections.extend(plot_strong_suite(
            df_omp, "omp_block", "omp_cyclic",
            "Strong Scaling — Pure OpenMP Single-Node (place=pack:excl)",
            out, base_p=1, relative_label=False,
        ))
        generated.append(out)
    else:
        skipped.append("03_strong_omp_pack.png (missing strong_omp_pack.csv)")

    if df_mpi_pack is not None and df_mpi_scat is not None:
        out = args.out_dir / "04_pack_vs_scatter.png"
        md_sections.extend(plot_pack_vs_scatter(df_mpi_pack, df_mpi_scat, out))
        generated.append(out)
    else:
        skipped.append("04_pack_vs_scatter.png")

    sched_files = {
        "static": args.results_dir / "omp_sched_static.csv",
        "dynamic,256": args.results_dir / "omp_sched_dynamic256.csv",
        "guided,64": args.results_dir / "omp_sched_guided64.csv",
    }
    sched_dfs = {k: df for k, p in sched_files.items() if (df := load_csv(p)) is not None}
    if df_omp is not None and sched_dfs:
        out = args.out_dir / "05_omp_schedules_and_kahan.png"
        md_sections.extend(plot_omp_schedules_and_kahan(df_omp, sched_dfs, out))
        generated.append(out)
    else:
        skipped.append("05_omp_schedules_and_kahan.png")

    if df_hybrid is not None:
        out = args.out_dir / "06_strong_hybrid.png"
        md_sections.extend(plot_strong_suite(
            df_hybrid, "hybrid_block", None,
            "Strong Scaling — Hybrid MPI + OpenMP (4 Nodes × T Threads, place=scatter:excl)",
            out, base_p=4, relative_label=True,
        ))
        generated.append(out)
    else:
        skipped.append("06_strong_hybrid.png (waiting for strong_hybrid.csv)")

    if df_splits is not None:
        out = args.out_dir / "07_hybrid_splits_p64.png"
        md_sections.extend(plot_hybrid_splits(df_splits, out))
        generated.append(out)
    else:
        skipped.append("07_hybrid_splits_p64.png (waiting for hybrid_splits_p64.csv)")

    if any(d is not None for d in [df_mpi_pack, df_mpi_scat, df_omp, df_hybrid]):
        out = args.out_dir / "08_paradigm_comparison.png"
        plot_paradigm_comparison(df_mpi_pack, df_mpi_scat, df_omp, df_hybrid, out)
        generated.append(out)

    if df_weak is not None:
        out = args.out_dir / "09_weak_scaling.png"
        md_sections.extend(plot_weak_scaling(df_weak, out))
        generated.append(out)
    else:
        skipped.append("09_weak_scaling.png (waiting for weak_scaling.csv)")

    lb1d_lines = plot_load_balancing_1d(args.results_dir, args.out_dir / "10_load_balancing_1d.png")
    if lb1d_lines:
        md_sections.extend(lb1d_lines)
        generated.append(args.out_dir / "10_load_balancing_1d.png")
    else:
        skipped.append("10_load_balancing_1d.png (waiting for lb_1d.csv)")

    lbad_lines = plot_load_balancing_adaptive(args.results_dir, args.out_dir / "11_load_balancing_adaptive.png")
    if lbad_lines:
        md_sections.extend(lbad_lines)
        generated.append(args.out_dir / "11_load_balancing_adaptive.png")
    else:
        skipped.append("11_load_balancing_adaptive.png (waiting for lb_adaptive.csv)")

    args.tables_out.write_text("\n".join(md_sections), encoding="utf-8")

    print(f"Generated {len(generated)} plots in {args.out_dir}:")
    for p in generated:
        print(f"  + {p}")
    print(f"Summary tables written to {args.tables_out}")
    if skipped:
        print("Skipped (pending cluster results):")
        for s in skipped:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
