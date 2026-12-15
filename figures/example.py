import click
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MultipleLocator
import sys
sys.path.append("./")

import src.loaders.datasets as loaders
from src.utils import reconstruct_subgroups_from_csv

from plot_config import (
    PAPER_LABELFONTSIZE,
    PAPER_LEGENDFONTSIZE,
    PAPER_TICKFONTSIZE,
    TEXTWIDTH,
    init_plot_style,
    save_paper_figure,
)
init_plot_style(style="whitegrid", font_weight="normal", axes_linewidth=0.8)

@click.group()
def cli():
    pass

@cli.command()
def plot_intro_example():
    '''Plot the example on the first page of the paper.'''
    data = loaders.load("workload", "batik")

    # Read subgroups from saved results
    results = pd.read_csv(f"results/RQ3/syflow/workload/subgroups/batik.csv")
    subgroups, rules = reconstruct_subgroups_from_csv(data, results)

    plt.figure(figsize=(TEXTWIDTH, 0.7))
    plt.xlabel("Execution time (s)", fontsize=PAPER_LABELFONTSIZE, labelpad=2)
    plt.ylabel("Density", fontsize=PAPER_LABELFONTSIZE, labelpad=3)
    
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_color("black")
    plt.gca().spines['bottom'].set_color("black")
    plt.grid(visible=False)
    
    ax = plt.gca()
    ax.margins(x=0.025)
    
    # Paul Tol's colorblind-friendly palette
    color_background = "#EE7733"  # Orange
    color_subspace1 = "#4477AA"   # Blue
    color_subspace2 = "#228833"   # Green
    
    # Adaptive bandwidth calculation based on data spread/width
    # Narrower distributions get higher bandwidth (inverse relationship)
    def adaptive_bw(data_subset):
        data_range = data_subset.max() - data_subset.min()
        full_range = data["target"].max() - data["target"].min()
        
        # Inverse proportionality: narrower width → higher bandwidth
        relative_width = data_range / full_range
        bw = 0.2 / relative_width  # Fixed factor of 0.15
        return max(0.1, min(bw, 2.0))  # Clamp between 0.1 and 2.0
    
    # Calculate adaptive bandwidths
    bw_full = adaptive_bw(data["target"])
    bw_sub1 = adaptive_bw(data["target"][subgroups[3]])
    bw_sub2 = adaptive_bw(data["target"][subgroups[1]])
    
    # Plot the full distribution as KDE in gray
    sns.kdeplot(data["target"], color=color_background, linewidth=0.1, label="All configurations", fill=True, alpha=0.6, bw_adjust=bw_full)
    sns.kdeplot(data["target"][subgroups[3]], color=color_subspace1, linewidth=0.1, label="Subspace 1", fill=True, alpha=0.45, bw_adjust=bw_sub1)
    sns.kdeplot(data["target"][subgroups[1]], color=color_subspace2, linewidth=0.1, label="Subspace 2", fill=True, alpha=0.45, bw_adjust=bw_sub2)
    
    plt.tick_params(axis="x", labelsize=PAPER_TICKFONTSIZE, bottom=True, width=0.7, length=3, pad=2)
    plt.tick_params(axis="y", labelsize=PAPER_TICKFONTSIZE, left=True, width=0.7, length=3, pad=2)
    
    # Execution time starts at 0, so the distance of the peaks from zero is visible
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MultipleLocator(2))

    # Legend to the right of the plot
    plt.legend(
        fontsize=PAPER_LEGENDFONTSIZE,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        edgecolor="white",
        frameon=False,
        handletextpad=0.6,
        handlelength=1.0,
        borderaxespad=0,
        labelspacing=0.3,
    )
    save_paper_figure(plt.gcf(), "figures/out/intro_example.pdf")

if __name__ == "__main__":
    cli()