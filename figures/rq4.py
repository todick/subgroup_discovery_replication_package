import json
from math import ceil
from pathlib import Path

import sys

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from plot_config import (
    COLOR_PALETTE,
    LABELFONTSIZE,
    LEGENDFONTSIZE,
    MARKERLINEWIDTH,
    TICKFONTSIZE,
    darken_color,
    init_plot_style,
    load_experiment_results,
)
from plot_config import system_names
from stats_utils import compare_methods, write_stats_table

sys.path.insert(0, "./")
from src.config import Config_RQ4  # noqa: E402
from src.loaders.datasets import load as load_dataset  # noqa: E402

init_plot_style(style="whitegrid", font_weight="bold", axes_linewidth=0.5)

# Plot order; colors follow this order. Methods without results are skipped.
# CART comes last so it keeps the brown it has in RQ1-RQ3.
METHODS = ["linear", "sd_guided", "sd_guided_empty", "stepwise", "stepwise_empty", "cart"]
METHOD_NAMES = {
    "linear": "\\textsc{Main Effects}",
    "sd_guided": "\\textsc{Stepwise-Subspaces}",
    "sd_guided_empty": "\\textsc{Stepwise-Subspaces}$_\\emptyset$",
    "stepwise": "\\textsc{Stepwise-Interactions}",
    "stepwise_empty": "\\textsc{Stepwise-Interactions}$_\\emptyset$",
    "cart": "\\textsc{CART}",
}
DATASETS = ["distance_based", "workload"]
# (result column, label, file name part, has an Average panel).
# RMSE and MAE are in each system's own units, so they are not averaged across systems.
METRICS = [
    ("test_r2", "$R^2$", "r2", True),
    ("terms", "\\# Terms", "features", True),
    ("test_rmse", "RMSE", "rmse", False),
    ("test_mae", "MAE", "mae", False),
]
# The comparison in Section 4.3 of the paper, used by `table` and `stats`.
COMPARED_METHODS = ["linear", "stepwise_empty", "sd_guided_empty"]
# The paper describes only the empty-start variants, so its table names them without the subscript.
TABLE_NAMES = {
    **METHOD_NAMES,
    "sd_guided_empty": "\\textsc{Stepwise-Subspaces}",
    "stepwise_empty": "\\textsc{Stepwise-Interactions}",
}
# Tables 1 and 2 of the paper list the workload systems first.
TABLE_DATASETS = ["workload", "distance_based"]
# (result column, header, decimals, best). Cells are shaded by their rank within the row.
# RMSE and MAE are normalized by the system's mean performance (in %), so they can be averaged.
TABLE_COLUMNS = [
    ("test_r2", "$R^2$", 2, max),
    ("test_nrmse", "RMSE", 2, min),
    ("test_nmae", "MAE", 2, min),
    ("terms", "\\#Terms", 2, min),
]
# (result column, name, file name part, higher is better, comparable across systems).
# RMSE and MAE are in each system's own units, so their stats show mean ranks but no means.
STATS_METRICS = [
    ("test_r2", "R2", "r2", True, True),
    ("terms", "# terms", "terms", False, True),
    ("predicates", "# predicates", "predicates", False, True),
    ("predicates_per_term", "# predicates per term", "predicates_per_term", False, True),
    ("test_rmse", "RMSE", "rmse", False, False),
    ("test_mae", "MAE", "mae", False, False),
    ("test_nrmse", "normalized RMSE", "nrmse", False, True),
    ("test_nmae", "normalized MAE", "nmae", False, True),
]
AVERAGE_LABEL = "\\textit{Average}"
REFERENCE_LINE = dict(linestyle=(0, (3, 2)), linewidth=1.2, alpha=0.8)
GRID_COLUMNS = 4
LABEL_BOX = dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2", linewidth=0.3)
output_dir = Path("figures/out")


def get_output_path(filename):
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / filename


def mean_performance(dataset, casestudy, target):
    """Mean measured performance over all configurations of a system, as the RQ4 experiments load it."""
    raw_names = {latex: raw for raw, latex in system_names.items()}
    data = load_dataset(dataset, raw_names[casestudy])
    if data["target_name"] != target:  # e.g. VP9, where the experiments override the default target
        data = load_dataset(dataset, raw_names[casestudy], kwargs={"target": target})
    return float(np.mean(data["target"]))


def add_normalized_errors(df):
    """RMSE and MAE in % of the system's mean performance, so they are comparable across systems."""
    systems = df[["dataset", "casestudy", "target"]].drop_duplicates()
    means = {
        (dataset, casestudy): mean_performance(dataset, casestudy, target)
        for dataset, casestudy, target in systems.itertuples(index=False)
    }
    scale = df.apply(lambda row: 100 / means[(row["dataset"], row["casestudy"])], axis=1)
    df["test_nrmse"] = df["test_rmse"] * scale
    df["test_nmae"] = df["test_mae"] * scale
    return df


def count_predicates(row):
    """Model size in predicates: a main effect is one predicate, an interaction term one per
    option in the product (names joined by "$$"), and a subspace term one per condition of
    its rule (joined by " AND "). CART is not counted, as its leaves share predicates."""
    if row["method"] == "linear":
        return row["terms"]
    if row["method"].startswith("cart") or not isinstance(row.get("selected_features"), str):
        return np.nan
    terms = json.loads(row["selected_features"])
    if row["method"].startswith("stepwise"):
        return sum(len(term.split("$$")) for term in terms)
    return sum(len(term.split(" AND ")) for term in terms)


def load_results(dataset, methods=METHODS):
    """Merged per-system results of every method in `methods` that has some for this dataset."""
    frames = []
    for method in methods:
        df = load_experiment_results(f"results/RQ4/{method}/{dataset}")
        if not df.empty:
            df["method"] = method
            df["dataset"] = dataset
            frames.append(df)
    if not frames:
        click.echo(f"No merged RQ4 results for {dataset}. Run `python scripts/concat_csvs.py results/RQ4` first.")
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # Model size. A CART leaf is a conjunction of predicates, the same form as a Stepwise-Subspaces term,
    # so CART counts its leaves rather than the options it splits on.
    df["terms"] = df["n_model_features"] if "n_model_features" in df else np.nan
    if "num_leaves" in df:
        is_cart = df["method"].str.startswith("cart")
        df.loc[is_cart, "terms"] = df.loc[is_cart, "num_leaves"]
    if "coefficients" in df:
        # The workload loaders keep a constant workload column (one-hot: workload_<name>).
        # It is not a configuration option, so it does not count as a Main Effects term.
        is_linear = df["method"] == "linear"
        df.loc[is_linear, "terms"] -= df.loc[is_linear, "coefficients"].map(
            lambda coefficients: sum(name.startswith("workload_") for name in json.loads(coefficients)))
    df["predicates"] = df.apply(count_predicates, axis=1)
    df["predicates_per_term"] = df["predicates"] / df["terms"].replace(0, np.nan)
    for column, *_ in METRICS:
        if column not in df:
            df[column] = np.nan
        missing = [method for method in methods if df.loc[df["method"] == method, column].isna().any()]
        if missing:
            click.echo(f"{dataset}: some {', '.join(missing)} results have no {column}")
    return df


def methods_and_colors(df):
    """Methods that have results, in METHODS order, with colors fixed so they match across figures."""
    palette = sns.color_palette(COLOR_PALETTE, len(METHODS))
    methods = [method for method in METHODS if (df["method"] == method).any()]
    return methods, {method: palette[METHODS.index(method)] for method in methods}


def panels_for(df, with_average):
    """(label, rows) for each system, ordered by dataset, plus an Average that pools all seeds like RQ1."""
    systems = df[["dataset", "casestudy"]].drop_duplicates().sort_values(["dataset", "casestudy"])
    panels = [
        (system, df[(df["dataset"] == dataset) & (df["casestudy"] == system)])
        for dataset, system in systems.itertuples(index=False)
    ]
    return panels + [(AVERAGE_LABEL, df)] if with_average else panels


def tick_formatter(largest):
    """Tick labels without trailing zeros. Large errors get one suffix per axis (8k, 16k)."""
    if largest >= 1e6:
        divisor, suffix = 1e6, "M"
    elif largest >= 1e4:
        divisor, suffix = 1e3, "k"
    else:
        divisor, suffix = 1, ""
    return FuncFormatter(lambda value, _: f"${value / divisor:g}${suffix}" if value else "$0$")


def draw_boxes(ax, boxes):
    """Draw (position, values, color) boxes like RQ1: tinted face, darker outline, hollow outliers."""
    boxes = [(position, values, color) for position, values, color in boxes if len(values)]
    if not boxes:
        return
    positions, values, colors = zip(*boxes)
    parts = ax.boxplot(
        values,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        manage_ticks=False,
        boxprops=dict(linewidth=MARKERLINEWIDTH),
        whiskerprops=dict(linewidth=MARKERLINEWIDTH),
        capprops=dict(linewidth=MARKERLINEWIDTH),
        medianprops=dict(linewidth=MARKERLINEWIDTH),
        flierprops=dict(marker="o", markersize=3, markeredgewidth=0.5, markerfacecolor="none"),
    )
    for index, color in enumerate(colors):
        dark = darken_color(color)
        parts["boxes"][index].set_facecolor((*color, 0.7))
        parts["boxes"][index].set_edgecolor(dark)
        lines = parts["whiskers"][2 * index:2 * index + 2] + parts["caps"][2 * index:2 * index + 2]
        for line in lines + [parts["medians"][index]]:
            line.set_color(dark)
        parts["fliers"][index].set_markeredgecolor(dark)


def style_axis(ax, column, n_methods, largest):
    ax.set_xlim(-0.6, n_methods - 0.4)
    ax.set_xticks([])
    ax.tick_params(axis="x", bottom=False)
    ax.tick_params(axis="y", labelsize=TICKFONTSIZE, left=True, width=0.5, length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=column == "terms"))
    ax.yaxis.set_major_formatter(tick_formatter(largest))
    if column != "test_r2":
        ax.set_ylim(bottom=0)  # counts and errors start at zero so differences are not exaggerated
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")
    ax.grid(visible=True, which="major", axis="y", linestyle="--", linewidth=0.5, alpha=0.7)


def draw_reference(ax, value, color):
    """Dashed line at Linear's median. Below the boxes, its value goes in an empty band added at the bottom."""
    dark = darken_color(color)
    low, high = ax.get_ylim()
    if value >= low:
        ax.axhline(value, color=dark, zorder=1, **REFERENCE_LINE)
        return
    ax.set_ylim(low - 0.25 * (high - low), high)
    ax.text(
        0.03, 0.03, f"{METHOD_NAMES['linear']} ${value:.2f}$ $\\downarrow$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=TICKFONTSIZE - 2, color=dark,
    )


def draw_panel(ax, panel_df, column, methods, colors, linear_as_line=False):
    """One box per method for one metric. With linear_as_line, Linear is a median line instead of a box."""
    values = {method: panel_df.loc[panel_df["method"] == method, column].dropna().to_numpy() for method in methods}
    boxed = [method for method in methods if not (linear_as_line and method == "linear")]
    draw_boxes(ax, [(position, values[method], colors[method]) for position, method in enumerate(boxed)])
    largest = max((np.abs(values[method]).max() for method in boxed if len(values[method])), default=0)
    style_axis(ax, column, len(boxed), largest)
    if len(boxed) < len(methods) and len(values["linear"]):
        draw_reference(ax, float(np.median(values["linear"])), colors["linear"])


def legend_handle(method, color, as_line):
    if as_line:
        return Line2D([0], [0], color=darken_color(color), label=f"{METHOD_NAMES[method]} (median)", **REFERENCE_LINE)
    return Patch(facecolor=(*color, 0.7), edgecolor=darken_color(color), linewidth=MARKERLINEWIDTH, label=METHOD_NAMES[method])


def add_legend(fig, methods, colors, linear_as_line=False):
    handles = [legend_handle(method, colors[method], linear_as_line and method == "linear") for method in methods]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1.02),
        fontsize=LEGENDFONTSIZE - 1,
        edgecolor="white",
        handletextpad=0.3,
        borderaxespad=0.3,
        columnspacing=1.0,
        handlelength=0.7,
    )


def save(fig, filename):
    output_path = get_output_path(filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)
    click.echo(f"Wrote {output_path}")


def plot_metric(df, metric):
    """One metric for all systems of both datasets: a grid with one panel per system."""
    column, label, file_part, has_average = metric
    methods, colors = methods_and_colors(df)
    # Linear's much lower R² would otherwise squeeze the other boxes into a thin band.
    linear_as_line = column == "test_r2"
    panels = panels_for(df, has_average)
    n_rows = ceil(len(panels) / GRID_COLUMNS)
    fig, axes = plt.subplots(n_rows, GRID_COLUMNS, figsize=(7, 1.6 * n_rows + 0.6), squeeze=False)
    for ax, panel in zip(axes.flat, panels + [None] * (axes.size - len(panels))):
        if panel is None:
            ax.set_visible(False)
            continue
        panel_label, panel_df = panel
        draw_panel(ax, panel_df, column, methods, colors, linear_as_line)
        ax.set_title(panel_label, fontsize=LEGENDFONTSIZE - 1, pad=6, bbox=LABEL_BOX)
    add_legend(fig, methods, colors, linear_as_line)
    fig.text(0.02, 0.5, label, ha="center", va="center", rotation=90, fontsize=LABELFONTSIZE, color="black")
    plt.subplots_adjust(top=0.92, left=0.1, right=0.99, hspace=0.45, wspace=0.4)
    save(fig, f"rq4_{file_part}.pdf")


def plot_overview(df, dataset):
    """All four metrics for one dataset: one row per system, one column per metric."""
    methods, colors = methods_and_colors(df)
    rows = panels_for(df, with_average=True)
    fig, axes = plt.subplots(len(rows), len(METRICS), figsize=(7, 1.05 * len(rows) + 0.75), squeeze=False)
    for row_index, (row_label, row_df) in enumerate(rows):
        for col_index, (column, label, _, has_average) in enumerate(METRICS):
            ax = axes[row_index][col_index]
            if row_label == AVERAGE_LABEL and not has_average:
                ax.set_visible(False)
                continue
            draw_panel(ax, row_df, column, methods, colors)
            if row_index == 0:
                ax.set_title(label, fontsize=LEGENDFONTSIZE, pad=8, bbox=LABEL_BOX)
            if col_index == 0:
                ax.set_ylabel(row_label, fontsize=LEGENDFONTSIZE - 1, labelpad=4)
                ax.yaxis.label.set_bbox(LABEL_BOX)
    add_legend(fig, methods, colors)
    plt.subplots_adjust(top=0.95, bottom=0.03, left=0.1, right=0.99, hspace=0.3, wspace=0.5)
    save(fig, f"rq4_{dataset}.pdf")


def load_compared():
    """Results of COMPARED_METHODS on both datasets, with normalized RMSE and MAE."""
    frames = [load_results(dataset, COMPARED_METHODS) for dataset in DATASETS]
    frames = [frame for frame in frames if not frame.empty]
    return add_normalized_errors(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()


def per_system_means(df, column, methods):
    """Mean of a column over each system's splits: one row per (dataset, system), one column per method."""
    means = df.groupby(["dataset", "casestudy", "method"])[column].mean().unstack("method")
    return means.reindex(columns=methods)


# Shading by rank within a row: the best value is bold on HeatCell, the second best on a lighter
# HeatCell, the rest stays white. Ties share a rank. HeatCell is defined in the paper (colortbl).
RANK_SHADES = {1: 100, 2: 35}


def format_cells(values, decimals, best):
    """Print one row's values by method, shaded by their rank among the values as printed."""
    printed = {method: f"{value:.{decimals}f}" for method, value in values.items() if pd.notna(value)}
    distinct = sorted({float(text) for text in printed.values()}, reverse=best is max)
    cells = {}
    for method in values.index:
        if method not in printed:
            cells[method] = "--"
            continue
        rank = distinct.index(float(printed[method])) + 1
        text = f"\\textbf{{{printed[method]}}}" if rank == 1 else printed[method]
        shade = RANK_SHADES.get(rank)
        cells[method] = f"\\cellcolor{{HeatCell!{shade}}}{text}" if shade else text
    return cells


def write_table(df):
    """Tabular with test R², RMSE, MAE and # terms per system and method, then an Average row over the systems."""
    methods = [method for method in COMPARED_METHODS if (df["method"] == method).any()]
    means = {column: per_system_means(df, column, methods) for column, *_ in TABLE_COLUMNS}
    # Each system weighs the same in the Average; only systems with results for every method count.
    complete = pd.concat(means.values(), axis=1).dropna().index
    left_out = [system for _, system in means["test_r2"].index.difference(complete)]
    if left_out:
        click.echo(f"Left out of the Average because some results are missing: {', '.join(left_out)}")

    def row(label, values):
        cells = {column: format_cells(values[column], decimals, best) for column, _, decimals, best in TABLE_COLUMNS}
        return " & ".join([label] + [cells[column][method] for method in methods for column, *_ in TABLE_COLUMNS]) + " \\\\"

    width = len(TABLE_COLUMNS)
    headers = [header for _, header, *_ in TABLE_COLUMNS]
    lines = [
        f"\\begin{{tabular}}{{l{'r' * width * len(methods)}}}",
        "\\toprule",
        " & ".join([""] + [f"\\multicolumn{{{width}}}{{c}}{{{TABLE_NAMES[method]}}}" for method in methods]) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + i * width}-{1 + (i + 1) * width}}}" for i in range(len(methods))),
        " & ".join(["System"] + headers * len(methods)) + " \\\\",
    ]
    for dataset in TABLE_DATASETS:
        systems = [key for key in means["test_r2"].index if key[0] == dataset]
        if systems:
            lines.append("\\midrule")
            lines += [row(key[1], {column: means[column].loc[key] for column in means}) for key in systems]
    average = {column: means[column].loc[complete].mean() for column in means}
    lines += ["\\midrule", row("Average", average), "\\bottomrule", "\\end{tabular}"]
    output_path = get_output_path("rq4_table.tex")
    output_path.write_text("\n".join(lines) + "\n")
    click.echo("\n".join(lines))
    click.echo(f"Wrote {output_path}")


def write_per_system_csv(df):
    """Mean and standard deviation over each system's splits, for every metric and method."""
    columns = ["test_r2", "test_rmse", "test_mae", "test_nrmse", "test_nmae", "terms", "predicates", "predicates_per_term"]
    groups = df.groupby(["dataset", "casestudy", "method"])
    summary = groups[columns].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary.insert(0, "splits", groups.size())
    summary = summary.reset_index()
    summary["dataset"] = pd.Categorical(summary["dataset"], TABLE_DATASETS, ordered=True)
    summary["method"] = pd.Categorical(summary["method"], COMPARED_METHODS, ordered=True)
    output_path = get_output_path("rq4_per_system.csv")
    summary.sort_values(["dataset", "casestudy", "method"]).to_csv(output_path, index=False)
    click.echo(f"Wrote {output_path}")


def mean_ranks(long, names, higher_is_better):
    """Mean rank of each method over the systems (1 = best), from the per-system means the tests compare."""
    means = long.groupby(["casestudy", "method"])["value"].mean().unstack()[names].dropna()
    return means.rank(axis=1, ascending=not higher_is_better).mean()


def compare_metric(df, names, column, higher_is_better, comparable):
    """Friedman and pairwise Wilcoxon results for one metric, with each system as one block."""
    long = pd.DataFrame({
        # With the dataset in the block name, a system measured in both datasets stays two blocks.
        "casestudy": df["dataset"] + "/" + df["casestudy"],
        "method": df["method"].map(METHOD_NAMES),
        "value": df[column],
    })
    # As in RQ1-RQ2, the unit of analysis is the system: compare_methods averages its splits.
    omnibus, pairwise = compare_methods(long, names, level_col=None)
    ranks = mean_ranks(long, names, higher_is_better)
    for name in names:
        omnibus[f"rank {name}"] = ranks[name]
    if not comparable:
        # Means and medians across systems would mix units; ranks and the rank-biserial do not.
        omnibus = omnibus.drop(columns=[f"mean {name}" for name in names])
        pairwise = pairwise.drop(columns=["median_a", "median_b"])
    return omnibus, pairwise


@click.group()
def cli():
    pass


@cli.command()
def plot_each_metric():
    """One figure per metric with the systems of both datasets: test R², # features, RMSE and MAE."""
    frames = [frame for frame in (load_results(dataset) for dataset in DATASETS) if not frame.empty]
    if frames:
        df = pd.concat(frames, ignore_index=True)
        for metric in METRICS:
            plot_metric(df, metric)


@cli.command()
def plot_metrics():
    """All four metrics in one figure per dataset."""
    for dataset in DATASETS:
        df = load_results(dataset)
        if not df.empty:
            plot_overview(df, dataset)


@cli.command("table")
def table_command():
    """Test R², RMSE, MAE and # terms per system for the paper, and every metric per system as CSV."""
    df = load_compared()
    if not df.empty:
        write_table(df)
        write_per_system_csv(df)


@cli.command("stats")
def stats_command():
    """Friedman and pairwise Wilcoxon tests (Holm) for COMPARED_METHODS on every metric."""
    df = load_compared()
    if df.empty:
        return
    names = [METHOD_NAMES[method] for method in COMPARED_METHODS if (df["method"] == method).any()]
    for column, name, file_part, higher_is_better, comparable in STATS_METRICS:
        omnibus, pairwise = compare_metric(df, names, column, higher_is_better, comparable)
        write_stats_table(omnibus, output_dir, f"rq4_{file_part}_friedman", f"RQ4 {name}: methods (Friedman)")
        write_stats_table(pairwise, output_dir, f"rq4_{file_part}_pairwise", f"RQ4 {name}: methods (pairwise Wilcoxon, Holm)")


# Supplement: CART with each maximum depth (results/RQ4/cart_depth<d>) and with the depth chosen
# on the validation set (results/RQ4/cart), against the two stepwise approaches of the paper.
CART_DEPTHS = Config_RQ4().cart_depths
CART_DEPTH_METHODS = [f"cart_depth{depth}" for depth in CART_DEPTHS]
CART_COMPARED = ["stepwise_empty", "sd_guided_empty", "cart", *CART_DEPTH_METHODS]
CART_NAMES = {
    **TABLE_NAMES,
    "cart": "\\textsc{CART}, depth chosen on validation set",
    **{f"cart_depth{depth}": f"\\textsc{{CART}}, depth $\\leq {depth}$" for depth in CART_DEPTHS},
}
CART_OUTPUT_DIR = output_dir / "rq4_cart"


def load_cart_comparison():
    """Results of CART_COMPARED on both datasets, with normalized RMSE and MAE."""
    frames = [load_results(dataset, CART_COMPARED) for dataset in DATASETS]
    frames = [frame for frame in frames if not frame.empty]
    return add_normalized_errors(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()


def cart_averages(df):
    """Per-system means of every table column, and their average over the systems that have
    results for every method (so each system weighs the same)."""
    methods = [method for method in CART_COMPARED if (df["method"] == method).any()]
    means = {column: per_system_means(df, column, methods) for column, *_ in TABLE_COLUMNS}
    complete = pd.concat(means.values(), axis=1).dropna().index
    return methods, means, {column: means[column].loc[complete].mean() for column in means}


def write_cart_table(methods, averages):
    """Tabular with one row per method and the average of each metric over the systems.
    Bold marks the best value per column."""
    columns = [(column, header, decimals, best) for column, header, decimals, best in TABLE_COLUMNS]
    bold = {}
    for column, _, decimals, best in columns:
        printed = {method: f"{averages[column][method]:.{decimals}f}" for method in methods}
        target = best(float(text) for text in printed.values())
        bold[column] = {method: float(text) == target for method, text in printed.items()}
    lines = [
        f"\\begin{{tabular}}{{l{'r' * len(columns)}}}",
        "\\toprule",
        " & ".join(["Method"] + [header for _, header, *_ in columns]) + " \\\\",
        "\\midrule",
    ]
    for index, method in enumerate(methods):
        if method == "cart":
            lines.append("\\midrule")
        cells = []
        for column, _, decimals, _ in columns:
            text = f"{averages[column][method]:.{decimals}f}"
            cells.append(f"\\textbf{{{text}}}" if bold[column][method] else text)
        lines.append(" & ".join([CART_NAMES[method]] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    CART_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = CART_OUTPUT_DIR / "rq4_cart_depths_table.tex"
    path.write_text("\n".join(lines) + "\n")
    click.echo("\n".join(lines))
    click.echo(f"Wrote {path}")


def write_cart_per_system_csv(methods, means):
    """Mean over each system's splits, for every metric and method, plus CART's chosen depths."""
    frames = []
    for column, *_ in TABLE_COLUMNS:
        frame = means[column].stack().rename(column)
        frames.append(frame)
    summary = pd.concat(frames, axis=1).reset_index()
    path = CART_OUTPUT_DIR / "rq4_cart_depths_per_system.csv"
    summary.to_csv(path, index=False)
    click.echo(f"Wrote {path}")


def plot_cart_depths(methods, averages):
    """One panel per metric: CART's average over the systems for each maximum depth, with the
    stepwise approaches and CART with the depth chosen on the validation set as reference lines."""
    palette = sns.color_palette(COLOR_PALETTE, len(METHODS))
    colors = {
        "stepwise_empty": palette[METHODS.index("stepwise_empty")],
        "sd_guided_empty": palette[METHODS.index("sd_guided_empty")],
        "cart": palette[METHODS.index("cart")],
    }
    depths = [depth for depth in CART_DEPTHS if f"cart_depth{depth}" in methods]
    fig, axes = plt.subplots(1, len(TABLE_COLUMNS), figsize=(10, 2.4))
    for ax, (column, header, *_) in zip(axes, TABLE_COLUMNS):
        # Same style as the RQ1-RQ2 line plots: tinted markers with a darker edge on a faint
        # dashed line, in CART's color (brown) and with its marker (triangle) from RQ1-RQ3.
        values = [averages[column][f"cart_depth{depth}"] for depth in depths]
        ax.plot(depths, values, color=colors["cart"], linestyle="--", linewidth=1.0, alpha=0.5)
        ax.scatter(depths, values, marker="^", s=40, color=(*colors["cart"], 0.7),
                   edgecolors=darken_color(colors["cart"]), linewidths=MARKERLINEWIDTH, zorder=3,
                   label="\\textsc{CART}, depth $\\leq d$")
        # Reference lines in the colors the stepwise approaches have in the other RQ4 figures
        for method, style in [("stepwise_empty", "-"), ("sd_guided_empty", "-"), ("cart", ":")]:
            if method in methods:
                ax.axhline(averages[column][method], color=colors[method], linestyle=style,
                           linewidth=1.5, alpha=0.9, zorder=2, label=CART_NAMES[method])
        ax.set_xticks(depths)
        ax.set_xlabel("Maximum depth $d$", fontsize=LEGENDFONTSIZE)
        ax.set_title(header, fontsize=LEGENDFONTSIZE, pad=6, bbox=LABEL_BOX)
        ax.tick_params(labelsize=TICKFONTSIZE - 2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(visible=True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.08),
               fontsize=LEGENDFONTSIZE - 2, edgecolor="white")
    plt.subplots_adjust(wspace=0.35, bottom=0.2, top=0.82)
    path = CART_OUTPUT_DIR / "rq4_cart_depths.pdf"
    plt.savefig(path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)
    click.echo(f"Wrote {path}")


@cli.command("cart-depths")
def cart_depths_command():
    """Supplement: CART for each maximum depth from 1 to 5 against the two stepwise approaches."""
    df = load_cart_comparison()
    if df.empty:
        return
    methods, means, averages = cart_averages(df)
    write_cart_table(methods, averages)
    write_cart_per_system_csv(methods, means)
    plot_cart_depths(methods, averages)


if __name__ == "__main__":
    cli()
