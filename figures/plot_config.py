"""Shared plotting configuration for all figures."""
import colorsys
import glob
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns

# Color and font size constants
COLOR_PALETTE = "muted"
LABELFONTSIZE = 14
LEGENDFONTSIZE = 12
TICKFONTSIZE = 12
LEGENDTITLEFONTSIZE = 16
XLABELPAD = 6
YLABELPAD = 6
MARKERLINEWIDTH = 0.7

# Single-column paper layout (ACM TOSEM, acmsmall): \textwidth = 395.8225pt.
# Figures in the paper are created at this width and included with
# width=\linewidth, so the font sizes below are the sizes in print
# (body text: 10pt, captions: 9pt).
TEXTWIDTH = 395.8225 / 72.27  # inches
# Two figures side by side, each in a minipage of 0.485\linewidth
HALF_TEXTWIDTH = 0.485 * TEXTWIDTH
# Flat figures that do not need the full width (included with width=0.7\linewidth)
REDUCED_TEXTWIDTH = 0.7 * TEXTWIDTH
PAPER_LABELFONTSIZE = 9
PAPER_TICKFONTSIZE = 8
PAPER_LEGENDFONTSIZE = 8
PAPER_ANNOTFONTSIZE = 7
PAPER_PAD_INCHES = 0.01


def save_paper_figure(fig, path, width=TEXTWIDTH, max_iterations=8, tolerance=0.002):
    """Save a figure so that its tightly cropped PDF is exactly `width` inches wide.

    `bbox_inches="tight"` crops unused margins, so a figure created at the text
    width ends up narrower and is scaled up by LaTeX (enlarging all fonts). This
    adjusts the figure width (keeping its height) until the cropped output matches
    `width`, so that the figure can be included at scale 1.
    """
    height = fig.get_size_inches()[1]
    for _ in range(max_iterations):
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        actual = bbox.width + 2 * PAPER_PAD_INCHES
        if abs(actual - width) < tolerance:
            break
        fig.set_size_inches(fig.get_size_inches()[0] * width / actual, height)
    fig.savefig(path, bbox_inches="tight", pad_inches=PAPER_PAD_INCHES, dpi=300, format="pdf")

# System name mappings for LaTeX formatting
system_names = {
    "batik": "\\textsc{batik}",
    "dconvert": "\\textsc{dconvert}",
    "h2": "\\textsc{h2}",
    "jump3r": "\\textsc{jump3r}",
    "kanzi": "\\textsc{kanzi}",
    "lrzip": "\\textsc{lrzip}",
    "x264": "\\textsc{x264}",
    "xz": "\\textsc{xz}",
    "z3": "\\textsc{z3}",
    "7z": "\\textsc{7z}",
    "BerkeleyDBC": "\\textsc{BDB-C}",
    "Dune": "\\textsc{Dune}",
    "Hipacc": "\\textsc{HIPA$^{cc}$}",
    "JavaGC": "\\textsc{JavaGC}",
    "LLVM": "\\textsc{LLVM}",
    "LRZip": "\\textsc{lrzip}",
    "Polly": "\\textsc{Polly}",
    "VP9": "\\textsc{VP9}",
}


def init_plot_style(style="whitegrid", font_weight="bold", axes_linewidth=0.5):
    """Initialize matplotlib and seaborn plotting style.
    
    Args:
        style: Seaborn style (default: "whitegrid")
        font_weight: Font weight for labels (default: "bold")
        axes_linewidth: Width of axes lines (default: 0.5)
    """
    sns.set_theme(style=style)
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Linux Libertine O"],
        # Same fonts as the acmart class used by the paper (Libertine + newtxmath).
        "text.latex.preamble": (
            "\\usepackage[T1]{fontenc} \\usepackage[tt=false]{libertine} "
            "\\usepackage[libertine]{newtxmath} \\providecommand{\\CMcal}{\\mathcal}"
        ),
        "mathtext.fontset": "cm",
        "axes.labelsize": LABELFONTSIZE,
        "axes.linewidth": axes_linewidth,
        "lines.linewidth": 1.0,
        "font.weight": font_weight,
        "axes.labelweight": font_weight,
    })

def load_experiment_results(folder):
    """Load experiment results from CSV files in a folder.
    
    Args:
        folder: Path to folder containing CSV files
        
    Returns:
        DataFrame with combined results from all CSV files
    """
    casestudies = glob.glob(f"{folder}/*.csv")
    if not casestudies:
        return pd.DataFrame()

    dfs = [pd.read_csv(casestudy) for casestudy in casestudies]
    for casestudy, df in zip(casestudies, dfs):
        df["casestudy"] = casestudy.split("/")[-1].split("\\")[-1].split(".")[0]
    dfs = [df for df in dfs if not df.empty]
    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs)
    df["casestudy"] = df["casestudy"].replace(system_names)
    if "workload" in folder:
        df = df[df["casestudy"] != "\\textsc{lrzip}"]
    if "distance_based" in folder:
        df = df[df["casestudy"] != "\\textsc{lrzip}"]
        df = df[df["casestudy"] != "\\textsc{x264}"]
    return df

def darken_color(color, factor=0.5):
    """Return a darker version of the given color by reducing lightness."""
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0, l * factor)
    return colorsys.hls_to_rgb(h, l, s)

def set_scatter_edgecolors(ax):
    """Set scatter plot edge colors to darker versions of face colors with full opacity."""
    for collection in ax.collections:
        if hasattr(collection, 'get_facecolors') and len(collection.get_facecolors()) > 0:
            facecolors = collection.get_facecolors()
            # Clear collection-level alpha so per-vertex alpha values are used
            collection.set_alpha(None)
            # Restore facecolors with their embedded alpha
            collection.set_facecolors(facecolors)
            # Edge colors are darker and at full opacity (alpha=1.0)
            edgecolors = np.array([darken_color(fc[:3]) + (1.0,) for fc in facecolors])
            collection.set_edgecolors(edgecolors)

def get_edge_colors(palette):
    """Return edge colors as darker versions of the palette colors."""
    return [darken_color(c) for c in palette]