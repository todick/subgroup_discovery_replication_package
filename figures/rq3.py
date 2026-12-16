from matplotlib import gridspec
from matplotlib.colors import to_rgba
from scipy.signal import find_peaks
from scipy.stats import skew
import click
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
import sys
sys.path.append("./")

from src.eval.statistics import get_features_used, get_unique_subgroups, jaccard_index
from src.utils import reconstruct_subgroups_from_csv
import src.loaders.datasets as loaders
import src.loaders.distance_based as db
import src.loaders.workload as wl

from plot_config import (
    COLOR_PALETTE,
    LABELFONTSIZE,
    TICKFONTSIZE,
    XLABELPAD,
    PAPER_ANNOTFONTSIZE,
    PAPER_LABELFONTSIZE,
    PAPER_TICKFONTSIZE,
    TEXTWIDTH,
    save_paper_figure,
    system_names,
    init_plot_style,
    load_experiment_results,
    darken_color
)
init_plot_style(style="whitegrid", font_weight="normal", axes_linewidth=0.8) 

# Systems analyzed in the paper: lrzip is too small in both datasets, and x264 is measured in both,
# so its Kaltenecker et al. (distance_based) copy is left out. Loader keys differ in case.
EXCLUDED_SYSTEMS = {"workload": {"lrzip"}, "distance_based": {"LRZip", "x264"}}
TABLE_COLUMNS = ["num_samples", "num_features", "sgs_unique", "rule_num_features", "rule_length_min",
                 "rule_length_max", "rule_length_mean", "sgs_mean_jaccard", "coverage_mean", "coverage_total"]


def paper_systems(dataset):
    return [casestudy for casestudy in loaders.get_casestudy_names(dataset)
            if casestudy not in EXCLUDED_SYSTEMS[dataset]]


def system_stats(method, dataset, casestudy):
    """Table 2 statistics of one system, computed on its unique subspaces only.

    Subspaces are the configurations each crisp rule describes. Rules that describe the same
    configurations count once (the stored statistics include such duplicates in the rule
    statistics, and decide uniqueness on the method's own membership instead of the rule).
    Options count only if they vary: the workload loaders keep a constant workload column,
    which is not a configuration option.
    """
    stats = pd.read_csv(f"results/RQ3/{method}/{dataset}/stats/{casestudy}.csv").iloc[0].copy()
    data = loaders.load(dataset, casestudy)
    results = pd.read_csv(f"results/RQ3/{method}/{dataset}/subgroups/{casestudy}.csv")
    subgroups, _ = reconstruct_subgroups_from_csv(data, results)
    raw_rules = results["rule"].tolist()
    unique_rules = [raw_rules[next(i for i, sg in enumerate(subgroups) if np.array_equal(sg, unique))]
                    for unique in get_unique_subgroups(subgroups)]
    unique_subgroups = get_unique_subgroups(subgroups)
    lengths = [len(rule.split(" AND ")) for rule in unique_rules]
    pairs = [(a, b) for i, a in enumerate(unique_subgroups) for b in unique_subgroups[i + 1:]]
    stats["sgs_mean_jaccard"] = float(np.mean([jaccard_index(a, b) for a, b in pairs])) if pairs else 0.0
    stats["coverage_mean"] = float(np.mean([np.mean(sg) for sg in unique_subgroups]))
    stats["coverage_total"] = float(np.mean(np.any(unique_subgroups, axis=0)))
    features_used = set().union(*(get_features_used(rule, data["feature_names"]) for rule in unique_rules))
    stats["casestudy"] = casestudy
    stats["num_features"] = int(sum(len(np.unique(column)) > 1 for column in np.asarray(data["data"]).T))
    stats["sgs_unique"] = len(unique_rules)
    stats["rule_num_features"] = len(features_used)
    stats["rule_length_min"] = min(lengths)
    stats["rule_length_max"] = max(lengths)
    stats["rule_length_mean"] = float(np.mean(lengths))
    return stats


def format_table_row(name, row, average=False):
    def number(value, decimals):
        return f"{value:.{decimals}f}"
    samples = f"{row['num_samples']:,.2f}" if average else f"{int(row['num_samples']):,}"
    cells = [name, "$" + samples.replace(",", "\\,") + "$"]
    for column in TABLE_COLUMNS[1:]:
        integer = column in ("num_features", "sgs_unique", "rule_num_features", "rule_length_min", "rule_length_max")
        cells.append(number(row[column], 0 if integer and not average else 2))
    return " & ".join(cells) + " \\\\"


def write_paper_table(method, per_dataset, output_path):
    """Table 2 as in the paper: one block per dataset, then the average over all paper systems."""
    header = (
        "\\multicolumn{1}{l}{System} & $|\\mathcal{C}|$ & \\multicolumn{1}{r}{$|\\optionSpace|$} & $|\\mathcal{S}|$ & "
        "\\multicolumn{1}{r}{$|\\restOptionSpace|$} & $|s|_{\\text{\\tiny min}}$ & $|s|_{\\text{\\tiny max}}$ & "
        "\\multicolumn{1}{r}{$\\overline{|s|}$} & $\\overline{J}$ & $\\overline{\\text{cov}(\\confSubspace{s})}$ & "
        "${\\text{cov}(\\cup_{i=1}^{|\\mathcal{S}|} \\confSubspace{s_i})}$ \\\\"
    )
    lines = ["\\begin{tabular}{l|rr|rrrrr|rrr}", "\\toprule", header]
    for frame in per_dataset:
        lines.append("\\midrule")
        lines += [format_table_row(system_names.get(row["casestudy"], row["casestudy"]), row) for _, row in frame.iterrows()]
    everything = pd.concat(per_dataset, ignore_index=True)
    lines += ["\\midrule", format_table_row("Average", everything[TABLE_COLUMNS].astype(float).mean(), average=True),
              "\\bottomrule", "\\end{tabular}"]
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    click.echo(f"Wrote {output_path} ({len(everything)} systems, {int(everything['sgs_unique'].sum())} unique subspaces)")

def table(df, output_path):
    df = df[["casestudy", "num_samples", "num_features", "sgs_unique", "rule_num_features", "rule_length_min", "rule_length_max", "rule_length_mean", "sgs_mean_jaccard", "coverage_mean", "coverage_total"]]
    df['casestudy'] = df['casestudy'].replace(system_names)
    for col in df.columns[1:]:
        if df[col].dtype == 'float64' and df[col].apply(lambda x: x.is_integer()).all():
            df[col] = df[col].astype(int)

    df.rename(columns={
        "casestudy": "\\multicolumn{1}{l}{System}",
        "num_samples": "$|\\mathcal{C}|$",
        "num_features": "\\multicolumn{1}{r}{$|\\optionSpace|$}",
        "sgs_unique": "$|\\mathcal{S}|$",
        "rule_num_features": "\\multicolumn{1}{r}{$|\\restOptionSpace|$}",
        "rule_length_min": "$|s|_{\\text{\\tiny min}}$",
        "rule_length_max": "$|s|_{\\text{\\tiny max}}$",
        "rule_length_mean": "\\multicolumn{1}{r}{$\\overline{|s|}$}",
        "sgs_mean_jaccard": "$\\overline{J}$",
        "coverage_mean": "$\\overline{\\text{cov}(s)}$",
        "coverage_total": "${\\text{cov}(\\cup_{i=1}^{|\\mathcal{S}|} \\confSubspace{s_i})}$",
    }, inplace=True)
    print(type(df))
    df.to_latex(
        output_path,
        index=False,
        float_format=lambda x: f"{x:.2f}",
        column_format="lrrrrrrrrrr",
        escape=False,
        multirow=True,
        multicolumn=True,
    )

@click.group()
def cli():
    """Command line interface for generating RQ3 statistics tables."""
    pass

@cli.command()
@click.option("--method", type=click.Choice(["syflow", "beam-kl", "beam-mean", "cart", "dfs-mean", "rsd"]), default="syflow", help="Method to generate statistics for.")
def stats_tables(method):
    """Generate statistics tables for RQ3 (Table 2 of the paper: rq3_stats_<method>.tex)."""
    per_dataset = []
    for dataset in ["workload", "distance_based"]:
        df = pd.DataFrame([system_stats(method, dataset, casestudy) for casestudy in paper_systems(dataset)])
        table(df.copy(), f"figures/out/rq3_stats_{method}_{dataset}.tex")
        per_dataset.append(df)
    average = pd.concat(per_dataset, ignore_index=True)[TABLE_COLUMNS].astype(float).mean()
    average["casestudy"] = "Average"
    table(average.to_frame().T, f"figures/out/rq3_stats_{method}_avg.tex")
    write_paper_table(method, per_dataset, f"figures/out/rq3_stats_{method}.tex")

def plot_subgroups(target, subgroups, rules, which_sgs, label_x, output_path, bins=200, legend=True, stack=True):  
    plt.figure(figsize=(6, 3))
    plt.xlabel(label_x, fontsize=14, labelpad=6)
    plt.ylabel("")
    
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_visible(False)
    plt.gca().spines['bottom'].set_color('black')
    plt.grid(visible=True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    
    bins = np.histogram(target, bins=bins)[1]
    plt.hist(target, bins, alpha=0.3, color='gray')
    
    subgroup_histograms = []
    for sg in which_sgs:
        subgroup = target[subgroups[sg]]
        hist, _ = np.histogram(subgroup, bins)
        subgroup_histograms.append(hist)
    
    bottom = np.zeros_like(subgroup_histograms[0])
    for hist, sg in zip(subgroup_histograms, which_sgs):
        fill_color = to_rgba(plt.cm.tab10.colors[sg], alpha=0.6)
        edge_color = to_rgba(plt.cm.tab10.colors[sg], alpha=0.9)
        plt.bar(
            bins[:-1], hist, width=np.diff(bins), bottom=bottom, 
            # darker edge color, but same color as fill
            label=rules[sg], align='edge', color=fill_color, edgecolor=edge_color
        )
        if stack:
            bottom += hist
    plt.xticks(fontsize=10)
    plt.yticks([])
    if legend:
        # put legend above the plot
        plt.legend(fontsize=10, loc='upper center', bbox_to_anchor=(0.5, 1.2), edgecolor="white", ncol=1)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(f"{output_path}.pdf", bbox_inches='tight', dpi=300)

def plot_result(method, dataset, casestudy):
    data = loaders.load(dataset, casestudy)
    results = pd.read_csv(f"results/RQ3/{method}/{dataset}/subgroups/{casestudy}.csv")
    subgroups, rules = reconstruct_subgroups_from_csv(data, results)
    unique_subgroups = get_unique_subgroups(subgroups)
    # get original index of the subgroups
    unique_rules = []
    for sg in unique_subgroups:
        unique_rules.append(rules[[i for i, s in enumerate(subgroups) if np.array_equal(sg, s)][0]])

    # do a new plot every 5 subgroups if the number of subgroups exceeds 5
    if len(unique_subgroups) > 5:
        for i in range(0, len(unique_subgroups), 5):
            rls = rules[i:i+5]
            sgs = unique_subgroups[i:i+5]
            plot_subgroups(
                data["target"], 
                sgs, 
                rls, 
                range(len(rls)), 
                label_x="Performance", 
                output_path=f"figures/out/rq3_real_world/{method}/{dataset}_{casestudy}_{i+1}-{i+len(rls)}", 
                bins=75, 
                stack=False
            )
    else:
        plot_subgroups(
            data["target"], 
            unique_subgroups, 
            rules, 
            range(len(unique_subgroups)), 
            label_x="Performance", 
            output_path=f"figures/out/rq3_real_world/{method}/{dataset}_{casestudy}", 
            bins=75, 
            stack=False
        )

@cli.command()
@click.option("--method", type=click.Choice(["syflow", "beam-kl", "beam-mean", "cart", "dfs-mean", "rsd"]), default="syflow", help="Method to plot real-world subgroups for.")
def plot_real_world_subgroups(method):
    '''Plot real-world subgroups found by the selected method.'''
    for dataset in ["distance_based", "workload"]:
        for casestudy in paper_systems(dataset):
            plot_result(method, dataset, casestudy)

@cli.command()
@click.option("--method", type=click.Choice(["syflow", "beam-kl", "beam-mean", "cart", "dfs-mean", "rsd"]), default="syflow", help="Method to plot subgroup statistics for.")
def plot_distributional_characteristics(method):
    '''Plot distributional characteristics for subgroups found by the selected method.'''
    df = pd.DataFrame()
    for dataset in ["distance_based", "workload"]:
        for casestudy in paper_systems(dataset):
            data = loaders.load(dataset, casestudy)
            results = pd.read_csv(f"results/RQ3/{method}/{dataset}/subgroups/{casestudy}.csv")
            subgroups, rules = reconstruct_subgroups_from_csv(data, results)
            unique_subgroups = get_unique_subgroups(subgroups)
            for subgroup in unique_subgroups:
                original_index = [i for i, sg in enumerate(subgroups) if np.array_equal(sg, subgroup)][0]
                subgroup_mean = np.mean(data["target"][subgroup])
                subgroup_std = np.std(data["target"][subgroup])
                mean_shift = (subgroup_mean - data["target"].mean()) / (data["target"].max() - data["target"].min())
                relative_standard_deviation = subgroup_std / data["target"].std()
                subgroup_hist, _ = np.histogram(data["target"][subgroup], bins=25, range=(data["target"].min(), data["target"].max()))
                skewness = skew(subgroup_hist)
                peaks, _ = find_peaks(subgroup_hist)
                if len(peaks) <= 1:
                    modality = "Unimodal"
                elif len(peaks) == 2:
                    modality = "Bimodal"
                else:
                    modality = "Multimodal"
                df = pd.concat([df, pd.DataFrame({
                    "dataset": dataset,
                    "casestudy": casestudy,
                    "rule": rules[original_index],
                    "sg_idx": original_index,
                    "mean_shift": mean_shift,
                    "rel_std": relative_standard_deviation,
                    "skewness": skewness,
                    "modality": modality
                }, index=[0])], ignore_index=True)
    # Cache the characteristics so the figure can be restyled without reloading every system
    df.to_csv(f"results/RQ3/{method}/distributional_characteristics.csv", index=False)
    click.echo(f"{len(df)} unique subspaces across {df[['dataset', 'casestudy']].drop_duplicates().shape[0]} systems: "
               + ", ".join(f"{k} {v}" for k, v in df["modality"].value_counts().items()))

    fig = plt.figure(figsize=(TEXTWIDTH, 1.25))
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1], wspace=0.08, hspace=0.9)

    ax1 = fig.add_subplot(gs[0, 0])
    base_color = sns.color_palette(COLOR_PALETTE)[0]
    edge_color = darken_color(base_color)
    sns.histplot(
        data=df,
        x="mean_shift",
        ax=ax1,
        color=base_color,
        bins=16,
        alpha=0.7,
        edgecolor=edge_color,
        linewidth=0.7,
    )
    ax1.set_xlabel(r"Relative Mean Shift", fontsize=PAPER_LABELFONTSIZE, labelpad=2)
    ax1.set_ylabel("")
    ax1.set_yticks([])
    ax1.set_xlim(-0.8, 0.8)
    ax1.tick_params(axis="x", labelsize=PAPER_TICKFONTSIZE, bottom=True, width=0.7, length=3, pad=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color("black")
    ax1.grid(visible=True, which="major", linestyle="--", linewidth=0.7, alpha=0.7)
    # Add counts on top of bars
    for p in ax1.patches:
        if p.get_height() > 0:
            ax1.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.7,
                    f'{int(p.get_height())}', ha='center', va='bottom', fontsize=PAPER_ANNOTFONTSIZE)

    ax2 = fig.add_subplot(gs[1, 0])
    sns.histplot(
        data=df,
        x="rel_std",
        ax=ax2,
        color=base_color,
        bins=16,
        alpha=0.7,
        edgecolor=edge_color,
        linewidth=0.7,
    )
    ax2.set_xlabel(r"Relative Standard Deviation", fontsize=PAPER_LABELFONTSIZE, labelpad=2)
    ax2.set_ylabel("")
    ax2.set_yticks([])
    ax2.tick_params(axis="x", labelsize=PAPER_TICKFONTSIZE, bottom=True, width=0.7, length=3, pad=2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color("black")
    ax2.grid(visible=True, which="major", linestyle="--", linewidth=0.7, alpha=0.7)
    # Add counts on top of bars
    for p in ax2.patches:
        if p.get_height() > 0:
            ax2.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.7,
                    f'{int(p.get_height())}', ha='center', va='bottom', fontsize=PAPER_ANNOTFONTSIZE)

    ax3 = fig.add_subplot(gs[:, 1])
    sns.histplot(
        data=df,
        x="modality",
        ax=ax3,
        color=base_color,
        edgecolor=edge_color,
        linewidth=0.7,
        alpha=0.7,
        discrete=True,
        shrink=0.6,
    )
    ax3.set_xlabel("")
    ax3.set_ylabel("")
    ax3.set_yticks([])
    # align at top right corner
    ax3.tick_params(axis="x", labelsize=PAPER_TICKFONTSIZE, rotation=0, bottom=True, width=0.7, length=3, pad=2)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.spines["bottom"].set_color("black")
    ax3.grid(visible=True, which="major", linestyle="--", linewidth=0.7, alpha=0.7)
    # Add counts on top of bars
    for p in ax3.patches:
        if p.get_height() > 0:
            ax3.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.7,
                    f'{int(p.get_height())}', ha='center', va='bottom', fontsize=PAPER_ANNOTFONTSIZE)
    save_paper_figure(fig, "figures/out/rq3_distributional_characteristics.pdf")

if __name__ == "__main__":
    cli()