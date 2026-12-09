import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
from pathlib import Path

def compare_overlays(save_dir, dirs=[]):
    if not dirs:
        return

    cases = []
    for img_path in Path(dirs[0] + "/test_figures").iterdir():
        cases.append(img_path.name)

    for d in dirs:
        for c in cases:
            p = Path(d + "/test_figures/" + c)
            if not p.exists():
                raise FileNotFoundError(f"file {p} does not exist")

    for c in cases:
        fig, axs = plt.subplots((len(csv_list)), 2, figsize=(10, 5))

        for i, d in enumerate(dirs):
            p = Path(d + "/test_figures/" + c)

            img = mpimg.imread(p)
            axs[i].imshow(img)
            axs[i].set_title(d)
            axs[i].axis('off')

        fig.suptitle(f"{c}", fontsize=16)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{c}", dpi=300, bbox_inches="tight")
        plt.close()

def compare_history(dir):
    """
    Plots training/validation loss over epoch
    Pass in the directory containing the history.csv filed of a model run. The function will pull all .csv files from the specified directory and plot the training/validation loss over each epoch


    """
    #Create Path from directory
    directory = Path(dir)

    if not directory.is_dir():
            raise ValueError("Directory not found")

    #Create a list of the .csv files we want to plot
    csv_list = list(directory.glob("*.csv"))

    #Pull the values we want to plot from each plot and plot the values alongside each other
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    for i, f in enumerate(csv_list):

        csv_df = pd.read_csv(f)

        epochs = csv_df["epoch"]
        # training_loss = csv_df["loss"]
        # val_loss = csv_df["val_loss"]

        # training_IOU = csv_df["iou_coef"]
        # val_IOU = csv_df["val_iou_coef"]

        training_dice = csv_df['dice_coef']
        val_dice = csv_df['val_dice_coef']

        ax = axs.flat[i]
        ax.plot(epochs, val_dice, label="Validation Score", color="g", linestyle="--")
        ax.plot(epochs, training_dice, color= "b", label="Training Score")
        ax.set_title(f.stem)

    
    for ax in axs.flat:
        ax.set(xlabel='Epoch', ylabel='Score')

    fig.legend(["Validation Score", "Training Score"], loc="lower center", ncol=2)

    #Hide x labels and tick labels for top plots and y ticks for right plots.
    for ax in axs.flat:
        ax.label_outer()

    #Determine where the file will be saved
    output_file = directory / f"{directory.name}_plots.png"
  
    plt.savefig(output_file, dpi=300)

if __name__ == "__main__":

    '''
    # create side by side overlay images by case
    # input is directory to save to (must already exist) and list of model directories
    dirs = ["2-5D_fractal_results", "2D_fractal_results", "2-5D_unet_results", "2D_unet_results"]
    compare_overlays("overlay_sidebyside", dirs)
    '''
    # compare_history("/home/noorh/chem277b/CHEM277B_FinalProject/results/model_histories_10epoch")
