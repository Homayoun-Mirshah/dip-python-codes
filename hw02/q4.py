# %% Imports and Initializations

from pathlib import Path
import json

import cv2
import numpy as np
import hw02.functions as functions
from matplotlib import pyplot as plt

ROOT_DIR = Path(functions.__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent
ASSETS_DIR = ROOT_DIR / "assets"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use(PROJECT_DIR / "plot.mplstyle")

hand_img = cv2.imread(ASSETS_DIR / "Hand_periodic.png", cv2.IMREAD_GRAYSCALE)

if hand_img is None:
    raise ValueError("Failed to load the hand image.")

# %% Part I (Noise Peak Detection)

centered_spectrum = np.fft.fftshift(np.fft.fft2(hand_img))
magnitude_spectrum = np.abs(centered_spectrum)
log_magnitude_spectrum = np.log1p(magnitude_spectrum)

peak_detection_kernel = np.ones((15, 15), dtype=np.uint8)

dilated_magnitude = cv2.dilate(magnitude_spectrum, peak_detection_kernel)

peak_mask = magnitude_spectrum == dilated_magnitude
center_removal_mask = functions.distance_matrix(magnitude_spectrum) >= 50
valid_peak_mask = peak_mask & center_removal_mask

peak_magnitudes = magnitude_spectrum[valid_peak_mask]
peak_coordinates = np.argwhere(valid_peak_mask)

sorted_indices = np.argsort(peak_magnitudes)[::-1]
noise_peak_coordinates = peak_coordinates[sorted_indices[:4]]

center = np.array(centered_spectrum.shape) // 2
relative_noise_peak_coordinates = noise_peak_coordinates - center

results = {
    "noise_relative_coordinates": relative_noise_peak_coordinates.tolist()
}

with open(OUTPUT_DIR / "noise_peak_coordinates.json", "w") as file:
    json.dump(results, file, indent=4)

images = [
    functions.minmax_normalize(log_magnitude_spectrum),
    functions.minmax_normalize(
        np.log1p(
            magnitude_spectrum * valid_peak_mask
        )
    )
]
titles = [
    "Centered Log-Magnitude\n Spectrum",
    "Local Maxima Outside\n the Central Region"
]
fig, axes = plt.subplots(1, 2, figsize=(8, 8))
fig.suptitle("Periodic Noise Detection\n in\n the Fourier Domain")

for image, title, axis in zip(images, titles, axes):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

axes[0].scatter(
    noise_peak_coordinates[:, 1],
    noise_peak_coordinates[:, 0],
    s=80,
    marker="o",
    facecolors="none",
    edgecolors="red",
    linewidths=1.5,
    label="Detected Noise Peaks"
)

axes[0].legend(loc="upper left")

fig.savefig(
    OUTPUT_DIR / "periodic_noise_peak_detection.png"
)

# %% Part II (Notch-Reject Filtering)

notch_reject_transfer_function = functions.notch_filter(
    spectrum=centered_spectrum,
    filter_name="butterworth",
    d0=5,
    filter_type="reject",
    centers=noise_peak_coordinates,
    order=2
)

notch_filtered_spectrum = centered_spectrum * notch_reject_transfer_function
noise_spectrum = centered_spectrum - notch_filtered_spectrum


notch_filtered_img = np.real(
    np.fft.ifft2(
        np.fft.ifftshift(notch_filtered_spectrum)
    )
)
noise_pattern = np.real(
    np.fft.ifft2(
        np.fft.ifftshift(noise_spectrum)
    )
)

images = [
    hand_img,
    notch_filtered_img,
    functions.minmax_normalize(np.log1p(np.abs(notch_filtered_spectrum))),
    functions.minmax_normalize(np.abs(notch_reject_transfer_function))
]
titles = [
    "Noisy Image",
    "Filtered Image",
    "Filtered Spectrum",
    "Notch-Reject Transfer Function"
]

fig, axes = plt.subplots(2, 2, figsize=(6, 12))
fig.suptitle("Periodic Noise Removal\n Using\n Notch-Reject Filtering ($D_0=5, order=2$)")

for axis, image, title in zip(axes.flatten(), images, titles):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "notch_reject_filtering"
)

# %% Part III (Notch-Pass Filtering)

images = [
    hand_img,
    functions.minmax_normalize(noise_pattern)
]
titles = [
    "Noisy Image",
    "Noise Pattern"
]

fig, axes = plt.subplots(1, 2, figsize=(6, 6))
fig.suptitle("Periodic Noise Extraction\n Using\n Notch-Pass Filtering")

for image, title, axis in zip(images, titles, axes):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "periodic_noise_extraction.png"
)

# %% Part IV (Band-Reject Filtering)

radii = np.sqrt(np.sum(relative_noise_peak_coordinates ** 2, axis=1)).tolist()
radii = set(radii)

band_reject_transfer_function = functions.band_filter(
    spectrum=centered_spectrum,
    filter_name="butterworth",
    thickness=20,
    radii=radii,
    filter_type="reject",
    order=20
)

band_rejected_spectrum = centered_spectrum * band_reject_transfer_function
band_rejected_img = np.real(
    np.fft.ifft2(
        np.fft.ifftshift(band_rejected_spectrum)
    )
)
images = [
    hand_img,
    band_rejected_img,
    functions.minmax_normalize(np.log1p(np.abs(band_rejected_spectrum))),
    functions.minmax_normalize(np.abs(band_reject_transfer_function))
]
titles = [
    "Noisy Image",
    "Filtered Image",
    "Filtered Spectrum",
    "Band-Reject Transfer Function"
]

fig, axes = plt.subplots(2, 2, figsize=(6, 12))
fig.suptitle("Periodic Noise Removal\n Using\n Band-Reject Filtering ($thickness=20, order=20$)")

for axis, image, title in zip(axes.flatten(), images, titles):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "band_reject_filtering.png"
)

# %% The Last Part

plt.show()