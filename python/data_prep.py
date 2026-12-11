"""Prepare KiTS23 CT images and segmentation masks for 2D/2.5D training.

The pipeline has three stages:
1. Cache decompressed NIfTI volumes on disk for memory-mapped access.
2. Preprocess each CT slice and mask once, storing the resulting arrays in RAM for reuse throughout training or validation.
3. Construct TensorFlow datasets with foreground-aware training sampling or complete, ordered validation sampling.

CT images are clipped to [-54, 242] HU and optionally normalized.
Images use bilinear resizing, while segmentation masks use nearest-neighbor resizing to preserve the four discrete labels (0-3).

This script was written with assistance from AI tools.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import nibabel as nib
import tensorflow as tf

# All model inputs and segmentation masks use a predefined spatial resolution.
SIZE = (256, 256)

def cache_volume(source, target, dtype):
    """
    Cache a compressed NIfTI volume as an uncompressed .nii file.

    Reuse an existing cache if its stored datatype matches the requested datatype.
    Otherwise, convert and write a new file.

    A temporary directory is used so an incomplete write does not directly overwrite the final cache path.

    Parameters
    ----------
    source : str or Path
        Path to the original compressed NIfTI volume.
    target : Path
        Destination of the uncompressed cached volume.
    dtype : numpy dtype
        Datatype to use for the cached voxels.

    Returns
    -------
    nibabel image
        The cached NIfTI image object.
    """

    # Reuse a cached volume when it exists with the correct datatype.
    if target.is_file():
        cached = nib.load(target)
        if cached.get_data_dtype() == dtype:
            return cached

    # Load the original volume and convert its voxel values.
    volume = nib.load(source)
    data = np.asarray(volume.dataobj, dtype=dtype)

    # Ensure the output directory exists.
    # Write to a temporary location first, then move the completed file to its intended cache path.
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        nib.save(nib.Nifti1Image(data, volume.affine, volume.header, dtype=dtype), temporary)
        temporary.replace(target)

    return nib.load(target)

def prepare_files(data_dir, cache_dir, *, patient_ids):
    """
    Prepare and validate uncompressed CT/mask pairs for given patients.

    Processes patients in the order supplied by patient_ids.
    Each image/mask pair must have matching 3D dimensions and approximately matching affine transformations.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing images/ and segmentations/.
    cache_dir : str or Path
        Directory for cached uncompressed NIfTI files.
    patient_ids : iterable of str
        Patient identifiers to prepare.

    Returns
    -------
    list of tuples
        (image_cache_path, mask_cache_path, depth) for each patient.
        Depth is the number of axial slices (Z).
    """

    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)

    pairs = []

    for case_id in patient_ids:

        # Locate the original compressed CT image and segmentation.
        image = data_dir / "images" / f"{case_id}.nii.gz"
        mask = data_dir / "segmentations" / image.name

        if not image.is_file():
            raise FileNotFoundError(f"Missing image for {image.name}")
        if not mask.is_file():
            raise FileNotFoundError(f"Missing mask for {image.name}")

        # Cache CT intensities as float32 and integer class labels as uint8 to reduce mask storage requirements.
        image_out = cache_dir / "images" / f"{case_id}.nii"
        mask_out = cache_dir / "segmentations" / f"{case_id}.nii"

        a = cache_volume(image, image_out, np.float32)
        b = cache_volume(mask, mask_out, np.uint8)

        # Confirm the image and segmentation have identical 3D shapes so their voxels correspond to the same positions.
        if a.shape != b.shape or len(a.shape) != 3:
            raise ValueError(f"Shape mismatch for {image.name}: {a.shape} vs {b.shape}")

        # Confirm spatial alignment by mapping voxel coordinates into physical space.
        if not np.allclose(a.affine, b.affine, atol=1e-3):
            raise ValueError(f"Affine mismatch for {image.name}")

        # Record cache paths and the number of axial slices.
        pairs.append((image_out, mask_out, a.shape[0]))

    return pairs

def preprocess_slice(ct_slice, min_clip=-54, max_clip=242, normalize=True):
    """
    Clip, optionally normalize, and resize one axial CT slice.

    CT intensities are clipped to the selected HU window.
    The window was chosen according to the findings from Myronenko et al. (https://arxiv.org/pdf/2310.04110).
    When normalize=True, the clipped range is mapped to [0, 1].

    Parameters
    ----------
    ct_slice : np.ndarray
        One axial CT slice with shape (H, W).
    min_clip, max_clip : float
        Lower and upper bounds of the CT intensity window.
    normalize : bool
        Whether to scale the clipped intensities to [0, 1].

    Returns
    -------
    np.ndarray
        Preprocessed slice with shape (256, 256, 1).
    """

    # Clip CT intensities outside the chosen HU window.
    x = np.clip(ct_slice.astype(np.float32), min_clip, max_clip)

    # Normalize the clipped intensity range to [0, 1].
    if normalize:
        x = (x - min_clip) / (max_clip - min_clip)

    # Add a singleton channel axis, then resize the image.
    # Use bilinear interpolation for continuous CT values.
    return tf.image.resize(x[..., None], SIZE, method="bilinear").numpy()

def prepare_inputs(pairs, min_clip=-54, max_clip=242, normalize=True, *, image_dtype=np.float32):
    """
    Preprocess and store all slices of the selected patients in RAM.

    This function runs before the training dataset is iterated.
    This means the expensive clipping, normalization, and resizing operations are not repeated every epoch.

    Parameters
    ----------
    pairs : list of tuples
        (image_path, mask_path, depth) from prepare_files().
    min_clip, max_clip : float
        CT intensity clipping bounds.
    normalize : bool
        Whether to normalize clipped image values.
    image_dtype : numpy dtype
        Storage datatype for preprocessed CT images.

    Returns
    -------
    list of tuples
        Each tuple contains:
        - images: (Z, 256, 256), using image_dtype
        - masks: (Z, 256, 256), using uint8
    """

    cases = []

    for image_path, mask_path, depth in pairs:

        # Open uncompressed NIfTI volumes with memory-mapped access.
        vol = np.asanyarray(nib.load(str(image_path), mmap=True).dataobj)
        seg = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

        # Allocate storage for all preprocessed axial slices.
        images = np.empty((depth, *SIZE), dtype=image_dtype)
        masks = np.empty((depth, *SIZE), dtype=np.uint8)

        for z in range(depth):

            # Clip, normalize, and resize the CT slice once.
            images[z] = preprocess_slice(vol[z], min_clip, max_clip, normalize)[..., 0]

            # Resize the segmentation using nearest neighbors to preserve the integer labels 0, 1, 2, 3.
            masks[z] = tf.image.resize(seg[z][..., None], SIZE, method="nearest").numpy()[..., 0]

        # Keep the preprocessed image and mask arrays in memory.
        cases.append((images, masks))

    return cases

def augment_sample(x, y, rng):
    """Augment one extra tumor sample with a quarter-turn and brightness shift.
    """

    # Rotate the image and mask together by either -90° or +90°.
    direction = rng.choice([-1, 1])
    x = np.rot90(x, k=direction, axes=(0, 1))
    y = np.rot90(y, k=direction, axes=(0, 1))

    # Apply the same random brightness offset, sampled from [-0.05, 0.05], to every image channel.
    # Clip the normalized intensities to [0, 1].
    x = np.clip(x + rng.uniform(-0.05, 0.05), 0, 1)

    return x, y

def make_dataset(
    pairs, dimension=True, training=False, batch_size=1,
    min_clip=-54, max_clip=242, normalize=True,
    neg_per_pos=0.25, tumor_repeat=2, seed=42, *,
    get_epoch=None, image_dtype=np.float32
):
    """
    Build a TensorFlow dataset for 2D/2.5D multiclass segmentation.

    All selected patients are preprocessed once before dataset iteration.

    Training sampling:
    - Include all original slices containing foreground.
    - Keep each original tumor-containing slice unchanged and augment only its extra copies.
    - Randomly sample additional background-only slices.
    - Shuffle the samples using the base seed and epoch number.

    Validation sampling:
    - Include every axial slice exactly once.
    - Preserve the original slice order.

    Parameters
    ----------
    pairs : list of tuples
        Cached image path, mask path, and depth for each patient.
    dimension : bool
        True for 2.5D (three input channels), False for 2D.
    training : bool
        Whether to apply foreground-aware training sampling.
    batch_size : int
        Number of samples per TensorFlow batch.
    min_clip, max_clip : float
        CT intensity clipping bounds.
    normalize : bool
        Whether to normalize clipped images.
        Keep enabled when augmenting tumor copies.
        The brightness adjustment assumes intensities are in [0, 1].
    neg_per_pos : float
        Number of sampled negative slices relative to positives.
    tumor_repeat : int
        Total occurrences of each tumor-containing slice per epoch including the original sample.
        tumor_repeat=2 means one original sample plus one extra.
    seed : int
        Base seed for reproducible sampling.
    get_epoch : callable or None
        Returns the current epoch number for training sampling.
        Required for training.
    image_dtype : numpy dtype
        Storage datatype for preprocessed images.

    Returns
    -------
    tuple
        (tf.data.Dataset, n_samples), where n_samples is the
        number of individual slice samples per epoch.
    """

    # Enumerate every slice of every selected patient.
    # Each index identifies (patient position, axial slice index).
    indices = [(i, z)
               for i, (_, _, depth) in enumerate(pairs)
               for z in range(depth)
    ]

    if not indices:
        raise ValueError("No slices found")

    if training:

         # The epoch number is needed to produce deterministic, epoch-specific sampling, including after resumption.
        if get_epoch is None:
            raise ValueError("Training requires a get_epoch callback for reproducible sampling")

        # Identify foreground-containing and tumor-containing slices from the original-resolution segmentation masks.
        has_fg = []
        has_tumor = []

        for _, mask_path, _ in pairs:
            seg = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

            has_fg.extend((seg > 0).any(axis=(1, 2)))
            has_tumor.extend((seg == 2).any(axis=(1, 2)))

        has_fg = np.array(has_fg)
        has_tumor = np.array(has_tumor)

        # Convert Boolean flags to global indices into the slice list.
        pos_idx = np.flatnonzero(has_fg)
        neg_idx = np.flatnonzero(~has_fg)
        tumor_idx = np.flatnonzero(has_tumor)

        if len(pos_idx) == 0:
            raise ValueError("No slices with foreground found")

        # Keep a limited number of background-only slices to reduce class imbalance and unnecessary negative training samples.
        n_neg = min(int(neg_per_pos * len(pos_idx)), len(neg_idx))

        # Tumor slices already appear among positive samples.
        # Add tumor_repeat - 1 extra copies of each tumor slice.
        extra_tumor = np.tile(tumor_idx, max(tumor_repeat - 1, 0))
        n_samples = len(pos_idx) + len(extra_tumor) + n_neg

        # Total training samples per epoch, including duplicates.
        print(f"Foreground slices: {len(pos_idx)}")
        print(f"Tumor slices: {len(tumor_idx)}")
        print(f"Extra tumor samples: {len(extra_tumor)}")

    else:

        # Validation uses every slice from every selected patient.
        n_samples = len(indices)

    # Prepare the images and masks once, outside the generator.
    # These arrays remain available across subsequent epochs.
    prepared = prepare_inputs(pairs, min_clip, max_clip, normalize, image_dtype=image_dtype)

    def samples():
        """
        Yield ordered or sampled image/mask pairs for one epoch.
        """

        if training:

            # Create reproducible, epoch-specific randomness.
            # The same seed and epoch number produce the same negative selection and shuffled order.
            epoch_rng = np.random.default_rng([seed, get_epoch()])

            # Choose background-only slices without replacement.
            chosen_neg = epoch_rng.choice(neg_idx, size=n_neg, replace=False)

            # Combine all positives, extra tumor occurrences, and sampled negatives, then shuffle them.
            order = ([(k, False) for k in pos_idx] +
                     [(k, True) for k in extra_tumor] +
                     [(k, False) for k in chosen_neg])

            epoch_rng.shuffle(order)

        else:

            # Process every slice in its original order.
            order = [(k, False) for k in range(len(indices))]

        for (k, augment) in order:

            # Locate this sample within its patient volume.
            i, z = indices[k]
            vol, seg = prepared[i]

            if dimension:

                # For 2.5D, use adjacent axial slices as three channels, duplicating edge slices when needed.
                x = np.stack([vol[max(z-1, 0)], vol[z], vol[min(z+1, len(vol)-1)]], axis=-1)

            else:

                # For 2D, use only the center axial slice.
                x = vol[z][..., None]

            # Always predict the segmentation of the center slice.
            # Cast labels to int32 for the segmentation loss.
            y = seg[z].astype(np.int32)[..., None]

            if augment:
                x, y = augment_sample(x, y, epoch_rng)

            yield x.astype(np.float32, copy=False), y

    # Set the expected image and mask dimensions.
    channels = 3 if dimension else 1

    spec = (
        tf.TensorSpec((*SIZE, channels), tf.float32),
        tf.TensorSpec((*SIZE, 1), tf.int32)
    )

    # Create a TensorFlow dataset from the Python generator.
    # The generator reselects samples each epoch, while the preprocessed arrays remain available in memory.
    ds = tf.data.Dataset.from_generator(samples, output_signature=spec)

    # Specify the expected number of individual slice samples.
    ds = ds.apply(tf.data.experimental.assert_cardinality(n_samples))

    # Group samples into batches and prepare one future batch concurrently with model execution.
    return (ds.batch(batch_size).prefetch(1), n_samples)
