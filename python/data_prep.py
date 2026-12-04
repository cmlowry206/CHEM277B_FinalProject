"""
Data preparation functionality.

- Restored multiclass labels 0-3, foreground-aware sampling, tumor oversampling, seeded random shuffling, and -54 to 242 HU window.
- Preserved 2D/2.5D support, configurable data locations, and shared preprocessing function.

Written with help from AI.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import nibabel as nib
import tensorflow as tf

SIZE = (256, 256)

def cache_volume(source, target, dtype):
    if target.is_file():
        cached = nib.load(target)
        if cached.get_data_dtype() == dtype:
            return cached

    volume = nib.load(source)
    data = np.asarray(volume.dataobj, dtype=dtype)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        nib.save(nib.Nifti1Image(data, volume.affine, volume.header, dtype=dtype), temporary)
        temporary.replace(target)
    return nib.load(target)


def prepare_files(data_dir, cache_dir, *, patient_ids):
    """
    Cache uncompressed NIfTI pairs in the requested patient order.

    This function was written with AI tools
    """
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)

    pairs = []
    for case_id in patient_ids:
        image = data_dir / "images" / f"{case_id}.nii.gz"
        mask = data_dir / "segmentations" / image.name

        if not image.is_file():
            raise FileNotFoundError(f"Missing image for {image.name}")
        if not mask.is_file():
            raise FileNotFoundError(f"Missing mask for {image.name}")

        image_out = cache_dir / "images" / f"{case_id}.nii"
        mask_out = cache_dir / "segmentations" / f"{case_id}.nii"
        a = cache_volume(image, image_out, np.float32)
        b = cache_volume(mask, mask_out, np.uint8)

        if a.shape != b.shape or len(a.shape) != 3:
            raise ValueError(f"Shape mismatch for {image.name}: "
                             f"{a.shape} vs {b.shape}")

        if not np.allclose(a.affine, b.affine, atol=1e-3):
            raise ValueError(f"Affine mismatch for {image.name}")

        pairs.append((image_out, mask_out, a.shape[0]))

    return pairs

def preprocess_slice(ct_slice, min_clip=-54, max_clip=242, normalize=True):
    """Prepare one axial CT slice as (256, 256, 1).

    Default CT intensities range from -54 to 242 HU, in accordance with Myronenko et al.
    """
    x = np.clip(ct_slice.astype(np.float32), min_clip, max_clip)
    if normalize:
        x = (x - min_clip) / (max_clip - min_clip)
    return tf.image.resize(x[..., None], SIZE, method="bilinear").numpy()


def prepare_inputs(pairs, min_clip=-54, max_clip=242, normalize=True, *, image_dtype=np.float32):
    """Prepare each slice once before model.fit, not during"""
    cases = []
    for image_path, mask_path, depth in pairs:
        vol = np.asanyarray(nib.load(str(image_path), mmap=True).dataobj)
        seg = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)
        images = np.empty((depth, *SIZE), dtype=image_dtype)
        masks = np.empty((depth, *SIZE), dtype=np.uint8)
        for z in range(depth):
            images[z] = preprocess_slice(vol[z], min_clip, max_clip, normalize)[..., 0]
            masks[z] = tf.image.resize(seg[z][..., None], SIZE, method="nearest").numpy()[..., 0]
        cases.append((images, masks))
    return cases


def make_dataset(pairs, dimension=True, training=False, batch_size=1,
                 min_clip=-54, max_clip=242, normalize=True,
                 neg_per_pos=0.25, tumor_repeat=2, seed=42, *,
                 get_epoch=None, image_dtype=np.float32):
    """
    Generate 2D or 2.5D image stacks and multiclass center-slice masks.

    Input: (256, 256, 3) for 2.5D or (256, 256, 1) for 2D.
    Target: (256, 256, 1) int32, with labels 0-3.

    When training=True:
    - Keep every foreground-containing slice.
    - Repeat tumor-containing slices tumor_repeat times per epoch.
    - Sample neg_per_pos background-only slices per foreground slice.
    - Shuffle selected slices using a seeded random generator.

    When training=False:
    - Use every slice exactly once, without sampling or shuffling.
    """

    indices = [(i, z)
               for i, (_, _, depth) in enumerate(pairs)
               for z in range(depth)]

    if not indices:
        raise ValueError("No slices found")

    if training:
        if get_epoch is None:
            raise ValueError("Training requires a get_epoch callback for reproducible sampling")
        # Identify slices containing foreground and tumor
        has_fg = []
        has_tumor = []

        for _, mask_path, _ in pairs:
            seg = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

            has_fg.extend((seg > 0).any(axis=(1, 2)))
            has_tumor.extend((seg == 2).any(axis=(1, 2)))

        has_fg = np.array(has_fg)
        has_tumor = np.array(has_tumor)

        pos_idx = np.flatnonzero(has_fg)
        neg_idx = np.flatnonzero(~has_fg)
        tumor_idx = np.flatnonzero(has_tumor)

        if len(pos_idx) == 0:
            raise ValueError("No slices with foreground found")

        # Sample fewer background-only slices
        n_neg = min(int(neg_per_pos * len(pos_idx)), len(neg_idx))

        # Each tumor-containing slice appears tumor_repeat times total
        extra_tumor = np.tile(tumor_idx, max(tumor_repeat - 1, 0))
        n_samples = len(pos_idx) + len(extra_tumor) + n_neg

        print(f"Foreground slices: {len(pos_idx)}")
        print(f"Tumor slices: {len(tumor_idx)}")
        print(f"Extra tumor samples: {len(extra_tumor)}")

    else:
        n_samples = len(indices)

    prepared = prepare_inputs(pairs, min_clip, max_clip, normalize, image_dtype=image_dtype)

    def samples():
        if training:
            epoch_rng = np.random.default_rng([seed, get_epoch()])

            # Select background-only slices
            chosen_neg = epoch_rng.choice(neg_idx, size=n_neg, replace=False)

            order = np.concatenate([pos_idx, extra_tumor, chosen_neg])
            epoch_rng.shuffle(order)

        else:
            # Validation uses every slice once
            order = np.arange(len(indices))

        for k in order:
            i, z = indices[k]

            vol, seg = prepared[i]
            if dimension:
                x = np.stack([vol[max(z-1, 0)], vol[z], vol[min(z+1, len(vol)-1)]], axis=-1)
            else:
                x = vol[z][..., None]
            y = seg[z].astype(np.int32)[..., None]

            yield x.astype(np.float32, copy=False), y

    channels = 3 if dimension else 1

    spec = (
        tf.TensorSpec((*SIZE, channels), tf.float32),
        tf.TensorSpec((*SIZE, 1), tf.int32)
    )

    ds = tf.data.Dataset.from_generator(samples, output_signature=spec)
    ds = ds.apply(tf.data.experimental.assert_cardinality(n_samples))

    return (ds.batch(batch_size).prefetch(1), n_samples)