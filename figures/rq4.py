"""RQ4 figures, table and statistical tests: test R², model size, RMSE and MAE for each method.

Run from the repository root after merging the per-seed results:

    python scripts/concat_csvs.py results/RQ4
    python figures/rq4.py plot-each-metric   # one figure per metric, both datasets
    python figures/rq4.py plot-metrics       # all four metrics in one figure per dataset
    python figures/rq4.py table              # test R² and # terms per system, for the paper
    python figures/rq4.py stats              # Friedman and pairwise Wilcoxon tests per metric

plot-each-metric writes figures/out/rq4_<metric>.pdf: one panel per subject system
(distance_based first, then workload), plus an Average panel over all systems for R² and
# Terms (leaves for CART), with one box per method over the seeds. In the R² figure Linear is a dashed
line at its median rather than a box, so the axes zoom in on the selection methods; when
it falls below that range, its median is printed at the bottom of the panel.
plot-metrics writes figures/out/rq4_<dataset>.pdf with one row per system and one column
per metric. All metrics are on the test split. Like the other figures that use
load_experiment_results, both leave out lrzip (both datasets) and x264 (distance_based).

table and stats cover the comparison in Section 4.3 of the paper (COMPARED_METHODS): Linear,
CART, and stepwise and SD-guided selection from an empty model. Model size is the number of
terms; for CART, the number of leaves. table writes figures/out/rq4_table.tex, a tabular with
test R² and # terms (mean over each system's splits) and an Average row over the systems, and
figures/out/rq4_per_system.csv with the mean and standard deviation of every metric. RMSE and
MAE get no average, as they are in each system's own units. stats follows the RQ1-RQ2 protocol
in stats_utils: each system's mean over its splits is one block, compared with a Friedman test
and pairwise Wilcoxon signed-rank tests (Holm), written to
figures/out/stats/rq4_<metric>_{friedman,pairwise}.{csv,tex}.
"""

from math import ceil
from pathlib import Path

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
from stats_utils import compare_methods, write_stats_table

init_plot_style(style="whitegrid", font_weight="bold", axes_linewidth=0.5)

# Plot order; colors follow this order. Methods without results are skipped.
# CART comes last so it keeps the brown it has in RQ1-RQ3.
METHODS = ["linear", "sd_guided", "sd_guided_empty", "stepwise", "stepwise_empty", "cart"]
METHOD_NAMES = {
    "linear": "\\textsc{Linear}",
    "sd_guided": "\\textsc{SD-Guided}",
    "sd_guided_empty": "\\textsc{SD-Guided}$_\\emptyset$",
    "stepwise": "\\textsc{Stepwise}",
    "stepwise_empty": "\\textsc{Stepwise}$_\\emptyset$",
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
COMPARED_METHODS = ["linear", "cart", "stepwise_empty", "sd_guided_empty"]
# The paper describes only the empty-start variants, so its table names them without the subscript.
TABLE_NAMES = {
    **METHOD_NAMES,
    "sd_guided_empty": "\\textsc{SD-Guided}",
    "stepwise_empty": "\\textsc{Stepwise}",
}
# Tables 1 and 2 of the paper list the workload systems first.
TABLE_DATASETS = ["workload", "distance_based"]
# (result column, header, decimals, best). The best value in each row, as printed, is bold.
TABLE_COLUMNS = [
    ("test_r2", "$R^2$", 2, max),
    ("terms", "\\#Terms", 1, min),
]
# (result column, name, file name part, higher is better, comparable across systems).
# RMSE and MAE are in each system's own units, so their stats show mean ranks but no means.
STATS_METRICS = [
    ("test_r2", "R2", "r2", True, True),
    ("terms", "# terms", "terms", False, True),
    ("test_rmse", "RMSE", "rmse", False, False),
    ("test_mae", "MAE", "mae", False, False),
]
AVERAGE_LABEL = "\\textit{Average}"
REFERENCE_LINE = dict(linestyle=(0, (3, 2)), linewidth=1.2, alpha=0.8)
GRID_COLUMNS = 4
LABEL_BOX = dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2", linewidth=0.3)
output_dir = Path("figures/out")


def get_output_path(filename):
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / filename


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
    # Model size. A CART leaf is a conjunction of predicates, the same form as an SD-Guided term,
    # so CART counts its leaves rather than the options it splits on.
    df["terms"] = df["n_model_features"] if "n_model_features" in df else np.nan
    if "num_leaves" in df:
        is_cart = df["method"] == "cart"
        df.loc[is_cart, "terms"] = df.loc[is_cart, "num_leaves"]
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
    """Results of COMPARED_METHODS on both datasets."""
    frames = [load_results(dataset, COMPARED_METHODS) for dataset in DATASETS]
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def per_system_means(df, column, methods):
    """Mean of a column over each system's splits: one row per (dataset, system), one column per method."""
    means = df.groupby(["dataset", "casestudy", "method"])[column].mean().unstack("method")
    return means.reindex(columns=methods)


def format_cells(values, decimals, best):
    """Print one row's values by method. The best value as printed is bold, every one of them on a tie."""
    printed = {method: f"{value:.{decimals}f}" for method, value in values.items() if pd.notna(value)}
    target = best(float(text) for text in printed.values()) if printed else None
    cells = {}
    for method in values.index:
        if method not in printed:
            cells[method] = "--"
        elif float(printed[method]) == target:
            cells[method] = f"\\textbf{{{printed[method]}}}"
        else:
            cells[method] = printed[method]
    return cells


def write_table(df):
    """Tabular with test R² and # terms per system and method, then an Average row over the systems."""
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
    columns = ["test_r2", "test_rmse", "test_mae", "terms"]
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
    """Test R² and # terms per system for the paper, and every metric per system as CSV."""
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


if __name__ == "__main__":
    cli()
