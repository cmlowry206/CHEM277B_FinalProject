"""
Data preparation functionality.

- Restored multiclass labels 0-3, foreground-aware sampling, tumor oversampling, seeded random shuffling, and -54 to 242 HU window.
- Preserved 2D/2.5D support, configurable data locations, and shared preprocessing function.

Written with help from AI.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import nibabel as nib
import tensorflow as tf

SIZE = (256, 256)
DEFAULT_CACHE_WORKERS = 6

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

def preprocess_slice(vol, z, dimension=True, min_clip=-54, max_clip=242, normalize=True):
    """
    Preprocess three adjacent axial CT slices into one 2D or 2.5D input (dimension).

    Input: 3D CT volume (Z, H, W) and center-slice index z.
    Output: (256, 256, 3) for 2.5D or (256, 256, 1) for 2D.

    Default CT intensities range from -54 to 242 HU, in accordance with Myronenko et al.

    Refactored into a standalone function so training and evaluation can use the same process.
    """

    depth = vol.shape[0]

    if dimension:
        neighbors = [vol[min(max(z + delta, 0), depth - 1)]
                    for delta in (-1, 0, 1)]

        x = np.stack(neighbors, axis=-1).astype(np.float32)
    else:
        x = vol[z].astype(np.float32)[..., None]

    return _preprocess_images(x, min_clip, max_clip, normalize)


def _preprocess_images(images, min_clip, max_clip, normalize):
    images = np.clip(images, min_clip, max_clip)
    if normalize:
        images = (images - min_clip) / (max_clip - min_clip)
    return tf.image.resize(images, SIZE, method="bilinear").numpy()


def _source_version(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def prepare_training_cache(data_dir, case_ids, cache_dir, *,
                           min_clip=-54, max_clip=242, normalize=True,
                           workers=DEFAULT_CACHE_WORKERS):
    if workers < 1:
        raise ValueError("Cache workers must be at least 1")

    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    record_type = np.dtype([
        ("image", np.float32, SIZE),
        ("mask", np.uint8, SIZE),
        ("foreground", np.bool_),
        ("tumor", np.bool_),
    ], align=True)
    settings = ("v1", SIZE, min_clip, max_clip, normalize)

    def load_case(case_id):
        image_path = data_dir / "images" / f"{case_id}.nii.gz"
        mask_path = data_dir / "segmentations" / f"{case_id}.nii.gz"
        version = (_source_version(image_path), _source_version(mask_path))
        key = sha256(repr((version, settings)).encode()).hexdigest()[:20]
        target = cache_dir / f"{case_id}-{key}.npy"

        if not target.is_file():
            with TemporaryDirectory(dir=cache_dir, prefix=".building-") as temp:
                staging = Path(temp) / target.name
                _write_cached_case(image_path, mask_path, staging, record_type,
                                   min_clip, max_clip, normalize)
                if version != (_source_version(image_path), _source_version(mask_path)):
                    raise RuntimeError(f"Source files changed while caching {case_id}")
                staging.replace(target)

        return np.load(target, mmap_mode="r", allow_pickle=False)

    ordered_ids = sorted(case_ids)
    if workers == 1:
        return [load_case(case_id) for case_id in ordered_ids]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(load_case, ordered_ids))


def _write_cached_case(image_path, mask_path, target, record_type,
                       min_clip, max_clip, normalize):
    image = nib.load(image_path)
    mask = nib.load(mask_path)
    if image.shape != mask.shape or len(image.shape) != 3:
        raise ValueError(f"Shape mismatch for {image_path.name}: {image.shape} vs {mask.shape}")
    if not np.allclose(image.affine, mask.affine, atol=1e-3):
        raise ValueError(f"Affine mismatch for {image_path.name}")

    images = np.asarray(image.dataobj, dtype=np.float32)
    masks = np.asarray(mask.dataobj, dtype=np.uint8)
    cache = np.lib.format.open_memmap(target, mode="w+", dtype=record_type,
                                      shape=(len(images),))
    with tf.device("/CPU:0"):
        for start in range(0, len(images), 16):
            end = start + 16
            x = images[start:end, ..., None]
            y = masks[start:end]
            cache["image"][start:end] = _preprocess_images(
                x, min_clip, max_clip, normalize
            )[..., 0]
            cache["mask"][start:end] = tf.image.resize(
                y[..., None], SIZE, method="nearest"
            ).numpy()[..., 0]
            cache["foreground"][start:end] = (y > 0).any(axis=(1, 2))
            cache["tumor"][start:end] = (y == 2).any(axis=(1, 2))
    cache.flush()


def make_dataset(cases, dimension=True, training=False, batch_size=1,
                 neg_per_pos=0.25, tumor_repeat=2, seed=42):
    lengths = [len(case) for case in cases]
    offsets = np.cumsum([0, *lengths])
    case_by_slice = np.repeat(np.arange(len(cases)), lengths)

    if not len(case_by_slice):
        raise ValueError("No slices found")

    if training:
        has_fg = np.concatenate([case["foreground"] for case in cases])
        pos_idx = np.flatnonzero(has_fg)
        neg_idx = np.flatnonzero(~has_fg)
        tumor_idx = np.flatnonzero(np.concatenate([case["tumor"] for case in cases]))
        if not len(pos_idx):
            raise ValueError("No slices with foreground found")

        n_neg = min(int(neg_per_pos * len(pos_idx)), len(neg_idx))
        extra_tumor = np.tile(tumor_idx, max(tumor_repeat - 1, 0))
        n_samples = len(pos_idx) + n_neg + len(extra_tumor)
        print(f"Foreground slices: {len(pos_idx)}")
        print(f"Tumor slices: {len(tumor_idx)}")
        print(f"Extra tumor samples: {len(extra_tumor)}")
    else:
        n_samples = len(case_by_slice)

    rng = np.random.default_rng(seed)
    channels = 3 if dimension else 1
    image_shape = (*SIZE, channels)
    mask_shape = (*SIZE, 1)
    images = [case["image"] for case in cases]
    masks = [case["mask"] for case in cases]

    def batches():
        if training:
            chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
            order = np.concatenate([pos_idx, extra_tumor, chosen_neg])
            rng.shuffle(order)
        else:
            order = np.arange(len(case_by_slice))

        ordered_cases = case_by_slice[order]
        ordered_slices = order - offsets[ordered_cases]
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            x = np.empty((end - start, *image_shape), dtype=np.float32)
            y = np.empty((end - start, *mask_shape), dtype=np.int32)
            batch_indices = zip(ordered_cases[start:end], ordered_slices[start:end])
            for row, (i, z) in enumerate(batch_indices):
                if dimension:
                    x[row, ..., 0] = images[i][max(z - 1, 0)]
                    x[row, ..., 1] = images[i][z]
                    x[row, ..., 2] = images[i][min(z + 1, lengths[i] - 1)]
                else:
                    x[row, ..., 0] = images[i][z]
                y[row, ..., 0] = masks[i][z]
            yield x, y

    spec = (
        tf.TensorSpec((None, *image_shape), tf.float32),
        tf.TensorSpec((None, *mask_shape), tf.int32),
    )
    ds = tf.data.Dataset.from_generator(batches, output_signature=spec)
    n_batches = (n_samples + batch_size - 1) // batch_size
    ds = ds.apply(tf.data.experimental.assert_cardinality(n_batches))
    return ds.prefetch(tf.data.AUTOTUNE), n_samples
