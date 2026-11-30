"""
Image corruptions for the CIFAR-10 TEST set (Member 2: corruption / evaluation).

DATA CONTRACT (same as src/data.py):
    input : float32 NumPy array, shape (N, 32, 32, 3), values in [0, 1]
    output: float32 NumPy array, SAME shape, values clipped to [0, 1]
    labels: never touched - corruptions only change pixels, never the class.

Every function is deterministic: calling it twice with the same arguments
returns exactly the same array (Gaussian noise uses a fixed random seed).
The input array is never modified in place.

Severity settings (all values on the [0, 1] pixel scale):

    corruption          mild        medium      strong      how
    ------------------  ----------  ----------  ----------  -------------------------------
    gaussian_noise      sigma 0.04  sigma 0.08  sigma 0.12  x + N(0, sigma^2), per pixel
    gaussian_blur       sigma 0.5   sigma 1.0   sigma 1.5   Gaussian filter (pixels)
    rotation            5 deg       15 deg      30 deg      counter-clockwise, reflect pad
    brightness_dark     -0.10       -0.25       -0.40       x - delta
    brightness_bright   +0.10       +0.25       +0.40       x + delta
    contrast            x0.7        x0.5        x0.3        mean + factor * (x - mean)

For reference, Member 1's augmented model was TRAINED with: flips, +/-15 deg
rotation, +/-10% shifts, brightness +/-0.2, contrast +/-20% and noise sigma 0.03
(src/augmentations.py). Blur was NOT used in training, so blur is a corruption
the augmented model has never seen. Our "strong" levels are deliberately
outside the training ranges.

Run this file directly for a sanity check + example figures:
    python -m src.corruptions
"""

import numpy as np
from scipy import ndimage

SEED = 42  # same project-wide seed as src/utils.py

SEVERITIES = ("mild", "medium", "strong")

# ---- Severity parameters (documented in the table above and in docs/) ----
NOISE_SIGMA = {"mild": 0.04, "medium": 0.08, "strong": 0.12}
BLUR_SIGMA = {"mild": 0.5, "medium": 1.0, "strong": 1.5}
ROTATION_DEGREES = {"mild": 5, "medium": 15, "strong": 30}
BRIGHTNESS_DELTA = {"mild": 0.10, "medium": 0.25, "strong": 0.40}
CONTRAST_FACTOR = {"mild": 0.7, "medium": 0.5, "strong": 0.3}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _check_images(images):
    """Validate the data contract and return a float32 COPY of the images."""
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected images of shape (N, H, W, 3), got {images.shape}")
    if not np.issubdtype(images.dtype, np.floating):
        raise ValueError(f"Expected float images in [0, 1], got dtype {images.dtype}. "
                         "Use src.data.load_cifar10() (normalized) first.")
    if images.size and (images.min() < -1e-6 or images.max() > 1 + 1e-6):
        raise ValueError("Expected pixel values in [0, 1] - are the images normalized?")
    return images.astype(np.float32, copy=True)


def _check_severity(severity, table):
    if severity not in table:
        raise ValueError(f"Unknown severity {severity!r}; choose from {list(table)}")
    return table[severity]


def _finish(images):
    """Clip to the valid pixel range and return float32."""
    return np.clip(images, 0.0, 1.0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Corruptions
# ---------------------------------------------------------------------------
def add_gaussian_noise(images, severity, seed=SEED):
    """
    Add independent Gaussian noise to every pixel and colour channel.

    Simulates sensor / low-light camera noise. A fixed seed makes the noisy
    test set identical every time it is generated (and identical for both
    models). The same seed is used for every severity, so mild/medium/strong
    share the same noise *pattern* at different strengths.
    """
    images = _check_images(images)
    sigma = _check_severity(severity, NOISE_SIGMA)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(images.shape, dtype=np.float32) * sigma
    return _finish(images + noise)


def apply_gaussian_blur(images, severity):
    """
    Blur each image with a Gaussian filter (simulates out-of-focus / soft images).

    sigma is in pixels and is applied over height and width only (never across
    images or colour channels). scipy uses a kernel radius of
    round(4 * sigma), i.e. 5x5 / 9x9 / 13x13 kernels for mild / medium / strong,
    and 'reflect' padding at the borders. Output size stays 32x32x3.
    """
    images = _check_images(images)
    sigma = _check_severity(severity, BLUR_SIGMA)
    blurred = ndimage.gaussian_filter(images, sigma=(0, sigma, sigma, 0), mode="reflect")
    return _finish(blurred)


def rotate_images(images, severity):
    """
    Rotate every image counter-clockwise by a fixed angle about its centre.

    - Output stays 32x32 (reshape=False): the image is rotated in place, not
      enlarged, and nothing is zoomed or cropped on purpose.
    - Bilinear interpolation (order=1) computes the new pixel values.
    - The empty corners created by rotating are filled by mirroring the image
      edge ('reflect'), the same fill Member 1 used in training. This avoids
      black corners, which would be an extra, different corruption.
    """
    images = _check_images(images)
    angle = _check_severity(severity, ROTATION_DEGREES)
    rotated = ndimage.rotate(images, angle, axes=(2, 1), reshape=False,
                             order=1, mode="reflect")
    return _finish(rotated)


def change_brightness(images, severity, direction):
    """
    Shift every pixel up (brighter) or down (darker) by a fixed amount.

    Simulates over- / under-exposed photos. Pixels pushed past 0 or 1 are
    clipped, so very dark/bright regions lose detail - exactly like a real
    under/over-exposed photo.
    """
    if direction not in ("darker", "brighter"):
        raise ValueError("direction must be 'darker' or 'brighter'")
    images = _check_images(images)
    delta = _check_severity(severity, BRIGHTNESS_DELTA)
    sign = -1.0 if direction == "darker" else 1.0
    return _finish(images + sign * delta)


def darken_images(images, severity):
    return change_brightness(images, severity, "darker")


def brighten_images(images, severity):
    return change_brightness(images, severity, "brighter")


def reduce_contrast(images, severity):
    """
    Reduce contrast: pull every pixel toward its image's average colour.

        new = mean + factor * (old - mean)      (factor < 1)

    The mean is computed per image and per colour channel (as Keras'
    RandomContrast does), so overall brightness/colour is kept and only the
    difference between light and dark areas shrinks (a "washed-out" image).
    """
    images = _check_images(images)
    factor = _check_severity(severity, CONTRAST_FACTOR)
    mean = images.mean(axis=(1, 2), keepdims=True)
    return _finish(mean + factor * (images - mean))


# ---------------------------------------------------------------------------
# Registry: one place that lists every test condition
# ---------------------------------------------------------------------------
# corruption name -> (function, parameter table, human-readable parameter format)
CORRUPTIONS = {
    "gaussian_noise": (add_gaussian_noise, NOISE_SIGMA, "sigma={}"),
    "gaussian_blur": (apply_gaussian_blur, BLUR_SIGMA, "sigma={}px"),
    "rotation": (rotate_images, ROTATION_DEGREES, "{} deg"),
    "brightness_dark": (darken_images, BRIGHTNESS_DELTA, "-{}"),
    "brightness_bright": (brighten_images, BRIGHTNESS_DELTA, "+{}"),
    "contrast": (reduce_contrast, CONTRAST_FACTOR, "x{}"),
}

# Display names for tables / graphs
DISPLAY_NAMES = {
    "clean": "Clean",
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "rotation": "Rotation",
    "brightness_dark": "Darker",
    "brightness_bright": "Brighter",
    "contrast": "Low contrast",
}


def list_conditions(include_contrast=True):
    """
    Every test condition, in a fixed order: [("clean", "none"), (corruption, severity), ...].
    1 clean + 6 corruptions x 3 severities = 19 conditions (16 without contrast).
    """
    conditions = [("clean", "none")]
    for name in CORRUPTIONS:
        if name == "contrast" and not include_contrast:
            continue
        conditions += [(name, s) for s in SEVERITIES]
    return conditions


def describe(corruption, severity):
    """Human-readable parameter, e.g. describe('rotation', 'medium') -> '15 deg'."""
    if corruption == "clean":
        return "-"
    _, table, fmt = CORRUPTIONS[corruption]
    return fmt.format(table[severity])


def apply_corruption(images, corruption, severity):
    """
    Single entry point used by the evaluation pipeline.
    corruption == "clean" returns an unmodified float32 copy.
    """
    if corruption == "clean":
        return _check_images(images)
    if corruption not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption {corruption!r}; choose from {list(CORRUPTIONS)}")
    fn = CORRUPTIONS[corruption][0]
    return fn(images, severity)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
def run_checks(x, y):
    """Automatic checks on a batch of images. Raises AssertionError on failure."""
    x_before = x.copy()
    y_before = y.copy()
    for corruption, severity in list_conditions():
        out = apply_corruption(x, corruption, severity)
        again = apply_corruption(x, corruption, severity)
        assert out.shape == x.shape, f"{corruption}/{severity}: shape changed"
        assert out.dtype == np.float32, f"{corruption}/{severity}: dtype {out.dtype}"
        assert out.min() >= 0.0 and out.max() <= 1.0, f"{corruption}/{severity}: out of range"
        assert np.array_equal(out, again), f"{corruption}/{severity}: not deterministic"
        if corruption != "clean":
            assert not np.allclose(out, x), f"{corruption}/{severity}: image unchanged"
        diff = float(np.abs(out - x).mean())
        print(f"  {DISPLAY_NAMES[corruption]:<15} {severity:<7} {describe(corruption, severity):<12}"
              f" mean |change| = {diff:.4f}  range [{out.min():.2f}, {out.max():.2f}]")
    assert np.array_equal(x, x_before), "input images were modified in place"
    assert np.array_equal(y, y_before), "labels were modified"

    # Severity should increase the amount of change for every corruption.
    for name in CORRUPTIONS:
        changes = [np.abs(apply_corruption(x, name, s) - x).mean() for s in SEVERITIES]
        assert changes[0] < changes[1] < changes[2], f"{name}: severity not increasing {changes}"


def _sanity_check():
    import os
    from src.data import load_cifar10
    from src.plots import plot_corruption_examples, plot_corruption_overview

    _, (x_test, y_test) = load_cifar10()
    print("=== Corruption sanity check (first 500 test images) ===")
    run_checks(x_test[:500], y_test[:500])
    print("\nAll checks passed.\n")

    out_dir = os.path.join("results", "figures")
    plot_corruption_overview(x_test, y_test, out_dir)
    plot_corruption_examples(x_test, y_test, out_dir)


if __name__ == "__main__":
    _sanity_check()
