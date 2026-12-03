# %% Imports and Initialization

from pathlib import Path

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

chest_img = cv2.imread(ASSETS_DIR / 'Blur_Chest.png', cv2.IMREAD_GRAYSCALE)

if chest_img is None:
    raise ValueError("Failed to load the chest image.")

# %% Part I (Laplacian-Based Image Sharpening)

laplacian = functions.laplacian_filter(chest_img)
gaussian_d0 = 200
smoothed_img = functions.frequency_filter(
    img=chest_img,
    filter_name="gaussian",
    d0=gaussian_d0,
    padding_mode="symmetric"
)
log_response = functions.laplacian_filter(smoothed_img)

normalized_chest_img = functions.minmax_normalize(chest_img) / 255
normalized_laplacian = laplacian / np.max(np.abs(laplacian))
normalized_smoothed_img = functions.minmax_normalize(smoothed_img) / 255
normalized_log_response = log_response / np.max(np.abs(log_response))

c = -0.5
laplacian_sharpened_img = normalized_chest_img + c * normalized_laplacian
log_sharpened_img = normalized_chest_img + c * normalized_log_response

images = [
    normalized_chest_img,
    laplacian_sharpened_img,
    normalized_laplacian,
    normalized_smoothed_img,
    log_sharpened_img,
    normalized_log_response
]
titles = [
    "Degraded Image",
    "Laplacian Sharpening",
    "Normalized Laplacian",
    f"Gaussian-Smoothed Image ($D_0={gaussian_d0}$)",
    "LoG Sharpening",
    "Normalized LoG Response"
]

fig, axes = plt.subplots(2, 3, figsize=(12, 10))
fig.suptitle(
    f"Laplacian-Based Image Sharpening\n"
    f"$c={c}$, Gaussian $D_0={gaussian_d0}$",
)
for image, title, axis in zip(images, titles, axes.flat):
    if "Normalized" in title:
        im = axis.imshow(image, cmap="seismic", vmin=-1, vmax=1)
        fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
    else:
        axis.imshow(image, vmin=0, vmax=1)

    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "laplacian_sharpening_comparison.png",
)

# %% Part II (Unsharp Masking and High-Boost Filtering)

unsharp_mask = chest_img - smoothed_img
unsharp_sharpened_img = chest_img + unsharp_mask
highboost_filtered_img = chest_img + 3 * unsharp_mask

images = [chest_img, unsharp_mask,
          unsharp_sharpened_img, highboost_filtered_img]
titles = [
    "Degraded Image",
    "Unsharp Mask",
    "Unsharp Masking ($k=1$)",
    "High-Boost Filtering ($k=3$)"
]

fig, axes = plt.subplots(2, 2, figsize=(8, 10))
fig.suptitle(
    f"Unsharp Masking and High-Boost Filtering\n"
    f"Gaussian $D_0={gaussian_d0}$",
    fontsize=20
)
for image, title, axis in zip(images, titles, axes.flat):
    if title == "Unsharp Mask":
        limit = np.max(np.abs(image))
        im = axis.imshow(image, cmap="seismic",vmin=-limit, vmax=limit)
        fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
    else:
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)

    axis.set_title(title)
    axis.axis("off")

fig.savefig(
    OUTPUT_DIR / "unsharp_masking_and_highboost_comparison.png",
)

# %% Part III (High-Frequency Emphasis and Histogram Equalization)

k1, k2 = [0.5, 0.75]
high_frequency_emphasized_img = k1 * chest_img + k2 * unsharp_mask
emphasized_uint8 = np.rint(
    np.clip(high_frequency_emphasized_img, 0, 255)
).astype(np.uint8)
histogram_equalized_img = cv2.equalizeHist(emphasized_uint8)

images = [
    chest_img,
    high_frequency_emphasized_img,
    histogram_equalized_img
]
titles = [
    "Degraded Image",
    "High-Frequency Emphasis",
    "Histogram Equalization",
]

fig, axes = plt.subplots(1, 3, figsize=(10, 5))
fig.suptitle(
    "High-Frequency Emphasis and Histogram Equalization\n"
    f"$k_1={k1}$, $k_2={k2}$, $D_0={gaussian_d0}$"
)
for image, title, axis in zip(images, titles, axes.flat):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis("off")

fig.savefig(
    OUTPUT_DIR / "high_frequency_emphasis_and_histogram_equalization.png"
)

# %% Part IV (Image Restoration Using Full Inverse Filtering)

sigma = 3
full_inverse_result = functions.inverse_filter(
    img=chest_img,
    sigma=sigma,
    padding_mode="symmetric"
)

max_radii = [50, 100, 150, 200, 300]
limited_inverse_results = [
    functions.inverse_filter(
        img=chest_img,
        sigma=sigma,
        max_radius=radius,
        padding_mode="symmetric"
    ) for radius in max_radii
]

k_values = [1, 1e-1, 1e-2, 1e-3, 1e-5]
wiener_results = [
    functions.wiener_filter(
        img=chest_img,
        sigma=sigma,
        k=k,
        padding_mode="symmetric"
    ) for k in k_values
]

fig, axes = plt.subplots(1,3,figsize=(9, 4))
fig.suptitle(
    rf"Image Restoration Using Full Inverse Filtering ($\sigma={sigma}$)",
)

images = [
    chest_img,
    np.clip(full_inverse_result[0], 0, 255),
    functions.minmax_normalize(full_inverse_result[0])
]
titles = [
    "Degraded Image",
    "Full Inverse (Clipped)",
    "Full Inverse (Min-Max)",
]

for image, title, axis in zip(images, titles, axes.flat):
    axis.imshow(image, vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "full_inverse_filtering.png"
)

# %% Part V (Image Restoration Using Radially Limited Inverse Filtering)

fig, axes = plt.subplots(1,5,figsize=(12, 3))
fig.suptitle(
    rf"Image Restoration Using Radially Limited Inverse Filtering ($\sigma={sigma}$)"
)

for i, axis in enumerate(axes):
    axis.imshow(limited_inverse_results[i][0], vmin=0, vmax=255)
    axis.set_title(f"$D_{{max}}={max_radii[i]}$")
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "limited_inverse_filtering.png"
)

# %% Part VI

fig, axes = plt.subplots(1,5,figsize=(15, 5))
fig.suptitle(
    rf"Image Restoration Using Wiener Filtering ($\sigma={sigma}$)"
)

for i, axis in enumerate(axes):
    axis.imshow(wiener_results[i][0], vmin=0, vmax=255)
    axis.set_title(f"$K={k_values[i]:.0e}$")
    axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "wiener_filtering.png"
)

# %% Part VII

full_inverse_transfer_function = full_inverse_result[1]
limited_inverse_transfer_functions = [
    inverse_filter[1] for inverse_filter in limited_inverse_results
]
wiener_transfer_functions = [
    wiener_filter[1] for wiener_filter in wiener_results
]

rows, cols = full_inverse_transfer_function.shape
frequency_axis = np.arange(cols) - cols // 2

full_inverse_centerline = full_inverse_transfer_function[rows // 2, :]
limited_inverse_centerlines = [
    transfer_function[rows // 2, :] for transfer_function in limited_inverse_transfer_functions
]
wiener_centerlines = [
    transfer_function[rows // 2, :] for transfer_function in wiener_transfer_functions
]


fig, axes = plt.subplots(3, 1, figsize=(8, 12))
fig.suptitle("Centerline Profiles of Restoration Filter Transfer Functions")

axes[0].plot(frequency_axis, full_inverse_centerline)

for radius, centerline in zip(max_radii, limited_inverse_centerlines):
    axes[1].plot(
        frequency_axis, centerline,
        label=rf"$D_{{max}}={radius}$"
    )

for k, centerline in zip(k_values, wiener_centerlines):
    axes[2].plot(
        frequency_axis, centerline,
        label=f"$K={k:.0e}$"
    )

titles = [
    "Full Inverse",
    "Radially Limited Inverse",
    "Wiener Filter"
]

for axis, title in zip(axes, titles):
    axis.set_title(title, y=1.05)
    axis.set_yscale("symlog", linthresh=1)
    axis.set_ylabel("Filter Gain")
    axis.set_xlim(-600, 600)
    axis.set_ylim(0)
    axis.grid(True, alpha=0.2)

axes[1].legend(title="Maximum Radius", loc="upper left")
axes[2].legend(title="Regularization Constant", loc="upper left")
axes[2].set_xlabel("Frequency Bin")

fig.savefig(OUTPUT_DIR / "restoration_filter_centerline_profiles.png")

# %% The Last Part

plt.show()



