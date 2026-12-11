import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm
from PIL import Image
import argparse
from functools import partial

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_DIR = PROJECT_ROOT / "plot_results"
COLORS = plt.get_cmap("tab10").colors

def plot_overlays(save_dir, dirs):
    '''
        Create side by side overlays of each model's predictions
        New overlays will be saved in save_dir/overlays directory
    '''
    if not dirs:
        return

    # save images into overlays subdirectory
    overlay_dir = Path(save_dir) / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    # turn raw directory name into labels
    labels = dirs

    # and then turn dirs into full paths to open them
    dirs = [Path(d) for d in dirs]

    # build list of cases
    cases = sorted((dirs[0] / "test_figures").glob("case*_overlay.png"))

    for case in cases:

        # create figure with save for dir number of images (plus original and ground truth)
        fig, axs = plt.subplots(1, len(dirs) + 2,
                                figsize=(3 * (len(dirs) + 2), 3.5))

        for i, d in enumerate(dirs):

            p = d / "test_figures" / case.name

            if not p.exists():
                raise FileNotFoundError(f"File {p} does not exist")

            with Image.open(p) as img:

                width, height = img.size

                # Divide the image into three
                original = img.crop((0, 0, width // 3, height))
                ground_truth = img.crop((width // 3, 0, 2 * width // 3, height))
                prediction = img.crop((2 * width // 3, 0, width, height))

                # Only plot the original and ground truth once
                if i == 0:
                    axs[0].imshow(original)
                    axs[0].set_title("Original")

                    axs[1].imshow(ground_truth)
                    axs[1].set_title("Ground Truth")

                # Plot each model's prediction 2 over from current
                # (first two are original and truth)
                axs[i + 2].imshow(prediction)
                axs[i + 2].set_title(labels[i])

        # hdie all tick marks
        for ax in axs:
            ax.axis("off")

        # adjust borders
        fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01, wspace=0.04)

        # save figure
        fig.savefig(overlay_dir / case.name, dpi=300, bbox_inches="tight", pad_inches=0.05)

        # close because there are a lot and we run out of memory if we don't close them
        plt.close(fig)

def plot_epoch_metric(save_dir, dirs, metric='loss'):
    """
    Plots training/validation loss over epoch
    Pass in the directory containing the history.csv filed of a model run.
    The function will pull all .csv files from the specified directory and plot the training/validation loss over each epoch

    """
    if not dirs:
        return

    # create subplots to plot all models in one plot
    ncols = 2
    nrows = (len(dirs) + ncols - 1) // ncols

    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 5 * nrows), squeeze=False)

    for i, d in enumerate(dirs):

        directory = Path(d)
        csv_df = pd.read_csv(directory / "history.csv")

        epochs = csv_df["epoch"]
        train = csv_df[metric]
        val = csv_df[f"val_{metric}"]

        ax = axs.flat[i]

        ax.plot(epochs, val, label="Validation",
                color="g", linestyle="--")

        ax.plot(epochs, train, label="Training",
                color="b")

        ax.set_title(directory.name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.2)

    # hide unused subplots
    for ax in axs.flat[len(dirs):]:
        ax.set_visible(False)

    # Create a single legend without duplicate entries
    handles, labels = axs.flat[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", ncol=2)

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    output_file = Path(save_dir) / f"{metric}_plots.png"

    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_test_dice(save_dir, dirs):
    '''
        Creates histogram of all test case dice scores (kidney, tumor, and cysts)
    '''

    fig, axs = plt.subplots(3, 1, figsize=(10, 7))

    bins = np.linspace(0, 1, 21)

    labels = dirs

    for i, (d, l) in enumerate(zip(dirs, labels)):
        data = pd.read_csv(Path(d) / "test_metrics.csv")
        color = COLORS[i % len(COLORS)]

        for ax, metric in zip(axs, ["kidney", "tumor", "cyst"]):
            # don't plot nans
            scores = data[metric].dropna()
            mean = scores.mean()

            ax.hist(scores, bins=bins, histtype="step", linewidth=2,
                    color=color, density=True, label=f"{l} (mean={mean:.3f})")

    for ax, title in zip(axs, ["Kidney Dice", "Tumor Dice", "Cyst Dice"]):
        ax.set_title(title)
        ax.set_xlabel("Dice Score")
        ax.set_ylabel("Probability Density")
        ax.set_xlim(0, 1)
        ax.legend()
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/dice_histograms.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_mean_dice(save_dir, dirs):
    '''
        Plot dice score summary of means for each category (kidney, tumor, cyst)
    '''

    labels = dirs

    metrics = ["kidney", "tumor", "cyst"]
    x = np.arange(len(metrics))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (d, l) in enumerate(zip(dirs, labels)):
        data = pd.read_csv(Path(d) / "test_metrics.csv")
        means = [data[metric].dropna().mean() for metric in metrics]

        offset = (i - (len(dirs) - 1) / 2) * width

        bars = ax.bar(x + offset, means, width=width, color=COLORS[i % len(COLORS)], label=l)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(["Kidney", "Tumor", "Cyst"])
    ax.set_ylabel("Mean Dice Score")
    ax.set_title("Mean Dice Scores by Model")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(Path(save_dir) / "dice_means.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_times(save_dir, times):
    '''
        Plot epoch run times
        These were in a manually created csv with columns 'model', 'epoch1', 'epoch2', etc
    '''
    data = pd.read_csv(times)

    data["average"] = data.drop(columns="model").mean(axis=1)

    plt.bar(data["model"], data["average"])
    plt.title("Average Epoch Runtime By Model")
    plt.xlabel("Model")
    plt.xlabel("Average Seconds per Epoch")
    plt.savefig(f"{save_dir}/model_times.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":

    plots = ['means', 'hist', 'dice', 'iou', 'loss', 'overlay', 'all']
    parser = argparse.ArgumentParser(description="Generate plots for model training and evaluation.")

    # Location of the original compressed CT images and masks.
    parser.add_argument(
        "--plot",
        type=str,
        choices=plots,
        default='all',
        help="what type of plot to create. Options are {plots} (default all)"
    )

    parser.add_argument(
        "--save-to",
        type=Path,
        default=SAVE_DIR,
        help=f"directory to save plots to (default {SAVE_DIR})",
    )

    # anything after the other args is a list of directories to parse, require at least one
    parser.add_argument("dirs", nargs="+")

    args = parser.parse_args()
    args.save_to = args.save_to.expanduser().resolve()

    # create save directory if it doesn't exist
    args.save_to.mkdir(parents=True, exist_ok=True)

    # save all plotting routines as function calls
    # partial allows us to pass in args partially defined
    # all functions should have save_to and dirs as args in that order
    plot_functions = {
        'means': plot_mean_dice,
        'hist': plot_test_dice,
        'dice': partial(plot_epoch_metric, metric='dice_coef'),
        'iou': partial(plot_epoch_metric, metric='iou_coef'),
        'loss': partial(plot_epoch_metric, metric='loss'),
        'overlay': plot_overlays,
    }

    # if plots is all (default), iterate through and call them all
    # otherwise just call the specific one
    if args.plot == 'all':
        for func in plot_functions.values():
            func(args.save_to, args.dirs)
    else:
        plot_functions[args.plot](args.save_to, args.dirs)

    #this plotting routine is run manually because the csv is not automatically created
    #plot_times(args.save_to, path_to_times.csv):
