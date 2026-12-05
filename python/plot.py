import matplotlib.pyplot as plt
import matplotlib.image as mpimg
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
        fig, axs = plt.subplots(len(dirs), 1, figsize=(10, 5))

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

if __name__ == "__main__":

    '''
    # create side by side overlay images by case
    # input is directory to save to (must already exist) and list of model directories
    dirs = ["2-5D_fractal_results", "2D_fractal_results", "2-5D_unet_results", "2D_unet_results"]
    compare_overlays("overlay_sidebyside", dirs)
    '''