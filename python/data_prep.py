
from pathlib import Path
import numpy as np
import nibabel as nib
import tensorflow as tf

SIZE = (256, 256)

def prepare_files(data_dir, cache_dir="data/nii_cache"):
    """
    Convert compressed NIfTI files to uncompressed files
    that can be memory-mapped during training.

    This function was written with AI tools
    """
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)

    pairs = []
    images = sorted((data_dir / "images").glob("*.nii.gz"))

    if not images:
        raise FileNotFoundError(f"No .nii.gz images in {data_dir / 'images'}")

    for image in images:
        mask = data_dir / "segmentations" / image.name

        if not mask.exists():
            raise FileNotFoundError(f"Missing mask for {image.name}")

        image_out = (cache_dir / "images" / image.name.removesuffix(".gz"))
        mask_out = (cache_dir / "segmentations" / image.name.removesuffix(".gz"))

        for source, target, dtype in (
            (image, image_out, np.float32),
            (mask, mask_out, np.uint8),
        ):
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)

                nii = nib.load(str(source))
                data = np.asarray(nii.dataobj, dtype=dtype)

                nib.save(nib.Nifti1Image(data, nii.affine, nii.header.copy()), str(target))

                del data

        a = nib.load(str(image_out))
        b = nib.load(str(mask_out))

        if a.shape != b.shape or len(a.shape) != 3:
            raise ValueError(f"Shape mismatch for {image.name}: "
                             f"{a.shape} vs {b.shape}")

        if not np.allclose(a.affine, b.affine, atol=1e-3):
            raise ValueError(f"Affine mismatch for {image.name}")

        pairs.append((image_out, mask_out, a.shape[0]))

    return pairs

def preprocess_slice(vol, z, dimension=True, min_clip=-1000, max_clip=1000, normalize=True):
    """
    Preprocess three adjacent axial CT slices into one 2D or 2.5D input (dimension).

    Input: 3D CT volume (Z, H, W) and center-slice index z.
    Output: (256, 256, 1) float32 array.

    Refactored into a standalone function so training and evaluation can use the same process.
    """

    depth = vol.shape[0]

    if dimension:
        neighbors = [vol[min(max(z + delta, 0), depth - 1)]
                    for delta in (-1, 0, 1)]

        x = np.stack(neighbors, axis=-1).astype(np.float32)
    else:
        x = vol[z].astype(np.float32)[..., None]


    # Example CT intensity window.
    # Adjust for the anatomy being segmented.
    x = np.clip(x, min_clip, max_clip)
    if normalize:
        x = (x - min_clip) / (max_clip - min_clip)

    x = tf.image.resize(x, SIZE, method="bilinear").numpy().astype(np.float32)

    return x

def make_dataset(pairs, dimension=True, training=False, batch_size=1,
                 min_clip=-1000, max_clip=1000, normalize=True):
    """
    Generate 2D or 2.5D image stacks and center-slice masks.

    Assumes 2.5D dimension, 2D when dimension=False
    Assumes volume shape (Z, H, W).

    Input:  (256, 256, 3)
    Target: (256, 256, 1)

    This function was written with AI tools
    """

    indices = [(i, z)
               for i, (_, _, depth) in enumerate(pairs)
               for z in range(depth)]

    if not indices:
        raise ValueError("No slices found")

    def samples():
        images = [np.asanyarray(nib.load(str(p[0]), mmap=True).dataobj)
                for p in pairs]

        masks = [np.asanyarray(nib.load(str(p[1]), mmap=True).dataobj)
                for p in pairs]

        order = np.arange(len(indices))

        if training:
            np.random.default_rng().shuffle(order)

        for k in order:
            i, z = indices[k]

            vol = images[i]
            seg = masks[i]

            x = preprocess_slice(vol, z, dimension, min_clip, max_clip, normalize)

            # Binary segmentation of center slice.
            y = (np.asarray(seg[z]) > 0).astype(np.float32)[..., None]

            y = tf.image.resize(y, SIZE, method="nearest").numpy().astype(np.float32)

            yield x, y

    channels = 3 if dimension else 1

    spec = (tf.TensorSpec((*SIZE, channels), tf.float32), tf.TensorSpec((*SIZE, 1), tf.float32))

    ds = tf.data.Dataset.from_generator(samples, output_signature=spec)
    ds = ds.apply(tf.data.experimental.assert_cardinality(len(indices)))

    return (ds.batch(batch_size).prefetch(1), len(indices))
