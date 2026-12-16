import click
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import sys
from pathlib import Path

sys.path.append("../")

from plot_config import (
    COLOR_PALETTE,
    LABELFONTSIZE,
    LEGENDFONTSIZE,
    TICKFONTSIZE,
    XLABELPAD,
    YLABELPAD,
    MARKERLINEWIDTH,
    PAPER_LABELFONTSIZE,
    PAPER_LEGENDFONTSIZE,
    PAPER_TICKFONTSIZE,
    TEXTWIDTH,
    init_plot_style,
    save_paper_figure,
    load_experiment_results,
    darken_color,
)

init_plot_style(style="whitegrid", font_weight="bold", axes_linewidth=0.5)

DEFAULT_METHODS = ["beam-mean", "beam-kl", "dfs-mean", "rsd", "syflow"]
METHOD_NAME_MAP = {
    "beam-mean": "\\textsc{BS-$\\mu$}",
    "beam-kl": "\\textsc{BS-kl}",
    "dfs-mean": "\\textsc{DFS-$\\mu$}",
    "rsd": "\\textsc{RSD}",
    "syflow": "\\textsc{Syflow}",
}
METHOD_MARKERS = {
    "\\textsc{BS-$\\mu$}": "s",
    "\\textsc{BS-kl}": "s",
    "\\textsc{DFS-$\\mu$}": "D",
    "\\textsc{RSD}": "o",
    "\\textsc{Syflow}": "X",
}
PARAM_LABELS = {
    "alpha": r"$\gamma$",
    "beam_width": "Beam Width",
    "rsd_min_support": r"Min.\ Support",
    "lambd": r"$\lambda$",
}
PARAM_ORDER = ["alpha", "lambd", "beam_width", "rsd_min_support"]
PARAM_LOGSCALE = {"beam_width", "rsd_min_support"}
PARAM_CATEGORICAL = {"lambd"}  # evenly-spaced ticks because lambd includes 0
RQ1_DEFAULTS = {
    "alpha": 0.5,
    "beam_width": 40,
    "rsd_min_support": 0.025,
    "lambd": 0.5,
}

output_dir = Path("figures/out")


def load_hyperparameter_data():
    base = Path("results/hyperparameter_sensitivity")
    frames = []
    for method in DEFAULT_METHODS:
        folder = base / method / "workload"
        if not folder.exists():
            continue
        df = load_experiment_results(str(folder))
        if df.empty:
            continue
        df["method"] = METHOD_NAME_MAP[method]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fmt_tick(v):
    """Format a param value as a clean string (e.g. 20.0 -> '20', 0.025 -> '0.025')."""
    if v == int(v):
        return str(int(v))
    return str(v)


@click.group()
def cli():
    pass


@cli.command()
def plot_sensitivity():
    """Plot hyperparameter sensitivity, one panel per hyperparameter and one figure per number of seeded subspaces."""
    df = load_hyperparameter_data()
    if df.empty:
        print("No data found.")
        return
    # RSD's beam width is not exposed by its implementation (src/methods.py), so the sweep has no effect
    df = df[~((df["method"] == METHOD_NAME_MAP["rsd"]) & (df["param_name"] == "beam_width"))]

    df["mean_f1"] = df[["f1_0", "f1_1", "f1_2"]].sum(axis=1) / df["n_groups"]
    agg_df = (
        df.groupby(["method", "param_name", "param_value", "n_groups"], observed=True, as_index=False)
        .agg(mean_f1=("mean_f1", "mean"))
    )

    params = [p for p in PARAM_ORDER if p in agg_df["param_name"].unique()]
    method_names = [METHOD_NAME_MAP[m] for m in DEFAULT_METHODS]
    color_palette = sns.color_palette(COLOR_PALETTE, len(method_names))
    method_colors = dict(zip(method_names, color_palette))
    output_dir.mkdir(parents=True, exist_ok=True)

    for n_groups in sorted(agg_df["n_groups"].unique()):
        ng_df = agg_df[agg_df["n_groups"] == n_groups]
        fig, axes = plt.subplots(1, len(params), figsize=(TEXTWIDTH, 1.3), squeeze=False, sharey=True)
        axes = axes[0]

        for i, param in enumerate(params):
            ax = axes[i]
            param_df = ng_df[ng_df["param_name"] == param]
            x_vals = sorted(param_df["param_value"].unique())
            categorical = param in PARAM_CATEGORICAL
            x_positions = list(range(len(x_vals))) if categorical else x_vals

            for method in [m for m in method_names if m in set(param_df["method"])]:
                method_df = param_df[param_df["method"] == method].sort_values("param_value")
                color = method_colors[method]
                xs = [x_positions[x_vals.index(v)] for v in method_df["param_value"]] if categorical else method_df["param_value"]
                ax.plot(xs, method_df["mean_f1"], color=color, linestyle="--", linewidth=1.0, alpha=0.5)
                ax.scatter(xs, method_df["mean_f1"], marker=METHOD_MARKERS[method], s=14, color=(*color, 0.7),
                           edgecolors=darken_color(color), linewidths=MARKERLINEWIDTH, alpha=0.7, zorder=3)

            if param in PARAM_LOGSCALE:
                ax.set_xscale("log")
                ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xticks(x_positions)
            ax.set_xticklabels([fmt_tick(v) for v in x_vals])
            if param in RQ1_DEFAULTS:
                default_val = RQ1_DEFAULTS[param]
                xline = x_positions[x_vals.index(default_val)] if categorical else default_val
                ax.axvline(xline, color="gray", linestyle=":", linewidth=1.0, zorder=0)

            ax.set_xlabel(PARAM_LABELS.get(param, param), fontsize=PAPER_LABELFONTSIZE, labelpad=1)
            ax.set_ylabel("Mean F1" if i == 0 else "", fontsize=PAPER_LABELFONTSIZE, labelpad=2)
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, 0.5, 1.0])
            ax.tick_params(axis="x", labelsize=PAPER_TICKFONTSIZE - 1, bottom=True, width=0.5, length=3, pad=2)
            ax.tick_params(axis="y", labelsize=PAPER_TICKFONTSIZE, left=True, width=0.5, length=3, pad=2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("black")
            ax.spines["bottom"].set_color("black")
            ax.grid(visible=True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)

        leg_handles = [
            Line2D([0], [0], marker=METHOD_MARKERS[m], color=method_colors[m], linestyle="--", linewidth=1.0,
                   markersize=3.6, markerfacecolor=(*method_colors[m], 0.7),
                   markeredgecolor=darken_color(method_colors[m]), markeredgewidth=0.5)
            for m in method_names
        ] + [Line2D([0], [0], color="gray", linestyle=":", linewidth=1.0)]
        leg_labels = method_names + ["Setting in the paper"]
        plt.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.27, wspace=0.12)
        fig.legend(leg_handles, leg_labels, fontsize=PAPER_LEGENDFONTSIZE, loc="lower center",
                   bbox_to_anchor=((axes[0].get_position().x0 + axes[-1].get_position().x1) / 2, 0.86),
                   ncol=len(leg_handles), handletextpad=0.3, handlelength=1.8, columnspacing=1.0,
                   borderaxespad=0, frameon=False)
        out_path = output_dir / f"hyperparameter_sensitivity_n{n_groups}.pdf"
        save_paper_figure(fig, out_path)
        plt.close(fig)
        print(f"Saved to {out_path}")


if __name__ == "__main__":
    cli()


