# %% Imports and Initializations

import cv2
import json
import numpy as np
import hw02.functions as functions
from pathlib import Path
from time import perf_counter
from matplotlib import pyplot as plt


ROOT_DIR = Path(functions.__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent
ASSETS_DIR = ROOT_DIR / "assets"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use(PROJECT_DIR / "plot.mplstyle")


brain_img = cv2.imread(ASSETS_DIR / "Brain_CT.png", cv2.IMREAD_GRAYSCALE)
hand_img = cv2.imread(ASSETS_DIR / "Hand.png", cv2.IMREAD_GRAYSCALE)

brain_img_128 = cv2.resize(brain_img, (128, 128), interpolation = cv2.INTER_AREA)
brain_img_256 = cv2.resize(brain_img, (256, 256), interpolation=  cv2.INTER_AREA)
hand_img_256 = cv2.resize(hand_img, (256, 256), interpolation= cv2.INTER_AREA)

# %% Part I (Comparison of Separable 2D DFT and NumPy FFT)

separable_dft_duration = []
numpy_fft_duration = []

for i in range(1000):
    start = perf_counter()
    separable_dft = functions.dft_2d(brain_img_128)
    end = perf_counter()
    separable_dft_duration.append(end - start)

    start = perf_counter()
    numpy_fft = np.fft.fft2(brain_img_128)
    end = perf_counter()
    numpy_fft_duration.append(end - start)

dc_computed = float(np.real(separable_dft[0, 0]))
dc_expected = float(brain_img_128.size * np.mean(brain_img_128))

reconstructed_img = functions.dft_2d(separable_dft, inverse=True)
reconstruction_error = np.abs(
    np.real(reconstructed_img) - brain_img_128
)
reconstruction_imaginary_residual = np.abs(
    np.imag(reconstructed_img)
)

results = {
    "execution_time_in_seconds": {
        "separable_dft": {
            "mean": float(np.mean(separable_dft_duration)),
            "median": float(np.median(separable_dft_duration)),
            "std": float(np.std(separable_dft_duration))
        },
        "numpy_fft": {
            "mean": float(np.mean(numpy_fft_duration)),
            "median": float(np.median(numpy_fft_duration)),
            "std": float(np.std(numpy_fft_duration))
        }
    },
    "maximum_spectral_error": float(
        np.max(np.abs(separable_dft - numpy_fft))
    ),
    "dc_component": {
        "computed": dc_computed,
        "expected": dc_expected,
        "absolute_error": abs(dc_computed - dc_expected)
    },
    "reconstruction_validation": {
        "maximum_reconstruction_error": float(np.max(reconstruction_error)),
        "maximum_imaginary_residual": float(np.max(reconstruction_imaginary_residual))
    },
}

with open(OUTPUT_DIR / "dft_validation_results.json", "w") as file:
    json.dump(results, file, indent=4)


normalized_separable_log_magnitude = functions.minmax_normalize(
    np.log1p(
        np.abs(
            np.fft.fftshift(separable_dft)
        )
    )
)
normalized_fft_log_magnitude = functions.minmax_normalize(
    np.log1p(
        np.abs(
            np.fft.fftshift(numpy_fft)
        )
    )
)

spectra = [normalized_separable_log_magnitude, normalized_fft_log_magnitude]
titles = ["Separable DFT", "NumPy FFT"]

fig, axes = plt.subplots(1, 2, figsize=(6, 4))
fig.suptitle("Comparison\n of\n Separable 2D DFT and NumPy FFT")
for spectrum, title, axis in zip(spectra, titles, axes):
    axis.imshow(spectrum, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "dft_comparison.png"
)

# %% Part II (Fourier Magnitude and Phase Spectra of the Brain CT Image)

spectrum = np.fft.fft2(brain_img)
centered_brain_spectrum = np.fft.fftshift(spectrum)

magnitude_spectrum = np.abs(spectrum)
centered_magnitude_spectrum = np.abs(centered_brain_spectrum)
centered_log_magnitude_spectrum = np.log1p(centered_magnitude_spectrum)
phase_spectrum = np.angle(spectrum)

spectra = [
    magnitude_spectrum,
    centered_magnitude_spectrum,
    centered_log_magnitude_spectrum,
    phase_spectrum
]
titles = [
    "Magnitude\n",
    "Centered Magnitude\n",
    "Logarithmic\n Centered Magnitude",
    "Phase\n"
]

fig, axes = plt.subplots(2, 2, figsize=(6, 10))
fig.suptitle("Fourier Magnitude and Phase Spectra\n of\n the Brain CT Image")
for img, title, axis in zip(spectra, titles, axes.flat):
    if title == "Phase\n":
        axis.imshow(img, vmin=-np.pi, vmax=np.pi)
    else:
        axis.imshow(functions.minmax_normalize(img),vmin=0, vmax=255)

    axis.set_title(title, y=-0.12)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "fourier_magnitude_and_phase_spectra.png"
)

# %% Part III (Image Reconstruction from Fourier Magnitude and Phase)

brain256_spectrum = np.fft.fft2(brain_img_256)
hand256_spectrum = np.fft.fft2(hand_img_256)

brain256_spectrum_mag = np.abs(brain256_spectrum)
hand256_spectrum_mag = np.abs(hand256_spectrum)
brain256_spectrum_phase = np.angle(brain256_spectrum)
hand256_spectrum_phase = np.angle(hand256_spectrum)

reconstructed_brain_zero_phase = np.real(
    np.fft.ifft2(
        brain256_spectrum_mag
    )
)
reconstructed_brain_unit_mag = np.real(
    np.fft.ifft2(
        1 * np.exp(1j * brain256_spectrum_phase)
    )
)
reconstructed_brain_phase_hand_mag = np.real(
    np.fft.ifft2(
        hand256_spectrum_mag * np.exp(1j * brain256_spectrum_phase)
    )
)
reconstructed_brain_mag_hand_phase = np.real(
    np.fft.ifft2(
        brain256_spectrum_mag * np.exp(1j * hand256_spectrum_phase)
    )
)

reconstructed_images = [
    functions.minmax_normalize(
            np.log1p(
            functions.minmax_normalize(
                np.fft.fftshift(reconstructed_brain_zero_phase)
            )
        )
    ),
    functions.minmax_normalize(reconstructed_brain_unit_mag),
    functions.minmax_normalize(reconstructed_brain_phase_hand_mag),
    functions.minmax_normalize(reconstructed_brain_mag_hand_phase)
]
titles = [
    "Brain Magnitude, Zero Phase\n(Centered and Log-Scaled Display)",
    "Brain Phase, Unit Magnitude\n",
    "Brain Phase and Hand Magnitude\n",
    "Brain Magnitude and Hand Phase\n"
]

fig, axes = plt.subplots(2, 2, figsize=(9, 11))
fig.suptitle("Reconstructing Brain Image Using Different Spectra")
for reconstructed_image, title, axis in zip(reconstructed_images, titles, axes.flat):
    axis.imshow(reconstructed_image, vmin=0, vmax=255)
    axis.set_title(title, y=-0.13)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "reconstructing_brain_image_using_different_spectra.png"
)

# %% Part IV (Effect of DC Component Removal on Image Intensity)

dc_removed_spectrum = spectrum.copy()
dc_removed_spectrum[0, 0] = 0
dc_removed_img = np.real(
    np.fft.ifft2(dc_removed_spectrum)
)

dc_removed_img_min = np.min(dc_removed_img)
dc_removed_img_max = np.max(dc_removed_img)
dc_removed_img_mean = np.mean(dc_removed_img)

dc_removal_results = {
    "image_min_value": dc_removed_img_min,
    "image_max_value": dc_removed_img_max,
    "image_mean_value": dc_removed_img_mean,
}

with open(OUTPUT_DIR / "dc_removal_results.json", "w") as file:
    json.dump(dc_removal_results, file, indent=4)

images = [
    functions.minmax_normalize(dc_removed_img),
    np.clip(dc_removed_img, 0, 255)
]
titles = ["Min-Max Normalized", "Clipped"]

fig, axes = plt.subplots(1, 2, figsize=(6, 6))
fig.suptitle("Effect of DC Component Removal\n on\n Image Intensity")

for image, title, axis in zip(images, titles, axes):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "dc_removal_comparison.png"
)

# %% The Last Part

plt.show()