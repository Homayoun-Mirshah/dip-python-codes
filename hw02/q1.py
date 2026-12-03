# %% Imports and Initializations

from pathlib import Path

import cv2
import json
import numpy as np
import hw02.functions as functions
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Circle
from matplotlib import pyplot as plt


ROOT_DIR = Path(functions.__file__).resolve().parent
PROJECT_DIR = ROOT_DIR.parent
ASSETS_DIR = ROOT_DIR / "assets"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use(PROJECT_DIR / "plot.mplstyle")

knee_img = cv2.imread(ASSETS_DIR / "Knee.png", cv2.IMREAD_GRAYSCALE)

# %% Part I (Fourier Magnitude Spectrum of the Knee Image)

img_rows, img_cols = np.shape(knee_img)
padded_img = functions.zero_padding(knee_img, img_rows, img_cols)
centered_img = functions.centering(padded_img)
spectrum = np.fft.fft2(centered_img)
magnitude_spectrum = np.abs(spectrum)
log_spectrum = np.log1p(magnitude_spectrum)
normalized_log_spectrum = functions.minmax_normalize(log_spectrum)

fig, axes = plt.subplots(figsize=(6, 6))
fig.suptitle("Log-Magnitude Spectrum\n of\n the Knee Image")
axes.imshow(normalized_log_spectrum, vmin=0, vmax=255)
axes.axis("off")

radii = [10, 30, 60, 160]
colors = ["red", "blue", "green", "gold"]
alphas = {}
distance = functions.distance_matrix(spectrum)
power_spectrum = magnitude_spectrum ** 2
total_power = np.sum(power_spectrum)

for radius, color in zip(radii, colors):
    circle = Circle(
        (img_cols, img_rows),
        radius=radius,
        fill=False,
        edgecolor=color,
        label=f"$D_0 = {radius}$"
    )
    axes.add_patch(circle)

    inner_power = np.sum(
        power_spectrum[distance <= radius]
    )
    alpha = 100 * (inner_power / total_power)
    alphas[radius] = float(alpha)

axes.legend(loc="upper right", ncol=2, framealpha=1)

fig.savefig(
    OUTPUT_DIR / "knee_spectrum_with_circular_boundaries.png"
)

with open(OUTPUT_DIR / "alpha_values.json", "w") as file:
    json.dump(alphas, file, indent=4)

# %% Part II (Comparison of Low-Pass Filters)

fig = plt.figure(figsize=(14, 16))
fig.suptitle("Comparison of Low-Pass Filters", fontsize=24)
sub_figs = fig.subfigures(3, 1)

filter_names = ["Ideal", "Gaussian", f"Butterworth"]

for sub_fig, filter_name in zip(sub_figs, filter_names):
    title = filter_name + f" ($order=2$)" if filter_name == "Butterworth" else filter_name
    sub_fig.suptitle(title)
    axes = sub_fig.subplots(1, 4)
    for axis, radius in zip(axes, radii):
        low_pass_filtered = functions.frequency_filter(
            img=knee_img,
            filter_name=filter_name,
            d0=radius
        )
        axis.imshow(low_pass_filtered, vmin=0, vmax=255)
        axis.set_title(f"$D_0={radius}$")
        axis.axis("off")

fig.savefig(
    OUTPUT_DIR / "low_pass_filter_comparison.png"
)

# %% Part III (High-Pass Filtering with Independent Intensity Scaling)

hpf_radii = [30, 60, 160]
hfp_limits= []
fig = plt.figure(figsize=(9, 16))
fig.suptitle("High-Pass Filtering\n with\n Independent Intensity Scaling", fontsize=24)
sub_figs = fig.subfigures(3, 1)

for sub_fig, filter_name in zip(sub_figs, filter_names):
    title = filter_name + f" ($order=2$)" if filter_name == "Butterworth" else filter_name
    sub_fig.suptitle(title, y=0.95)
    axes = sub_fig.subplots(1, 3)
    for axis, radius in zip(axes, hpf_radii):
        high_pass_filtered = functions.frequency_filter(
            img=knee_img,
            filter_name=filter_name,
            d0=radius,
            low_pass=False
        )
        limit = np.max(np.abs(high_pass_filtered))
        hfp_limits.append(limit)
        axis.imshow(high_pass_filtered, vmin=-limit, vmax=limit)
        axis.set_title(f"$D_0={radius}, L={limit:.0f}$")
        axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "high_pass_filter_comparison_independent_scaling.png"
)

# %% Part IV (High-Pass Filtering with Shared Intensity Scaling)

global_hpf_limit = max(hfp_limits)

fig = plt.figure(figsize=(9, 16))
fig.suptitle(
    f"High-Pass Filtering\n with\n Shared Intensity Scaling ($L={global_hpf_limit:.0f}$)"
)
sub_figs = fig.subfigures(3, 1)

for sub_fig, filter_name in zip(sub_figs, filter_names):
    title = filter_name + f" ($order=2$)" if filter_name == "Butterworth" else filter_name
    sub_fig.suptitle(title, y=0.95)
    axes = sub_fig.subplots(1, 3)
    for axis, radius in zip(axes, hpf_radii):
        high_pass_filtered = functions.frequency_filter(
            img=knee_img,
            filter_name=filter_name,
            d0=radius,
            low_pass=False
        )
        axis.imshow(high_pass_filtered, vmin=-global_hpf_limit, vmax=global_hpf_limit)
        axis.set_title(f"$D_0={radius}$")
        axis.axis('off')

fig.savefig(
    OUTPUT_DIR / "high_pass_filter_comparison_shared_scaling.png"
)

# %% Part V (Spatial Impulse Responses of Low-Pass Filters)

ideal_impulse_response = np.real(
    functions.centering(
        np.fft.ifft2(
            functions.centering(
                functions.ideal_filter(distance, 30), img_rows, img_cols
            )
        )
    )
)
gaussian_impulse_response = np.real(
    functions.centering(
        np.fft.ifft2(
            functions.centering(
                functions.gaussian_filter(distance, 30), img_rows, img_cols
            )
        )
    )
)
butterworth_impulse_response = np.real(
    functions.centering(
        np.fft.ifft2(
            functions.centering(
                functions.butterworth_filter(distance, 30, order=2), img_rows, img_cols
            )
        )
    )
)

impulse_responses = [
    ideal_impulse_response,
    gaussian_impulse_response,
    butterworth_impulse_response
]
global_impulse_limit = max(
    [np.max(np.abs(impulse_response)) for impulse_response in impulse_responses]
)
norm = SymLogNorm(
    linthresh=global_impulse_limit / 1000,
    vmin=-global_impulse_limit,
    vmax=global_impulse_limit
)

fig, axes = plt.subplots(1, 3, figsize=(10, 5))
fig.suptitle("Spatial Impulse Responses\n of\n Low-Pass Filters ($D_0=30$)")

for impulse_response, filter_name, axis in zip(impulse_responses, filter_names, axes):
    title = filter_name  + f" ($order=2$)" if filter_name == "Butterworth" else filter_name

    axis.imshow(
        impulse_response,
        norm=norm
    )
    axis.set_title(title)
    axis.set_xlim(img_cols - 500, img_cols + 500)
    axis.set_ylim(img_rows + 500, img_rows - 500)
    axis.axis("off")

fig.savefig(
    OUTPUT_DIR / "impulse_response_comparison.png"
)

# %% Part VI (Centerline Profiles of Low-Pass Impulse Responses)

center_rows = [impulse_response[img_rows, :] for impulse_response in impulse_responses]
colors = [
    "cyan",
    "red",
    "gold"
]

fig, axes = plt.subplots(3, 1, figsize=(8, 6))
fig.suptitle("Centerline Profiles\n of\n Low-Pass Impulse Responses ($D_0=30$)")
x_axis = np.arange(-img_cols, img_cols)
for filter_name, center_row, color, axis in zip(filter_names, center_rows, colors, axes):
    label = filter_name + f" ($order=2$)" if filter_name == "Butterworth" else filter_name

    axis.plot(x_axis, center_row, label=label, color=color)
    axis.set_xlim(-100, 100)
    axis.set_ylim(-0.001, 0.005)
    axis.set_xlabel("Spatial Offset (pixels)")
    axis.set_ylabel("Amplitude")
    axis.grid(True, linestyle="--", alpha=0.4, axis="both", color="grey")
    axis.axvline(x=0, color="black", linestyle="--", alpha=0.4)
    axis.axhline(y=0, color="black", linestyle="--", alpha=0.4)
    axis.legend(loc="upper left", fontsize=8)

fig.savefig(
    OUTPUT_DIR / "impulse_response_centerline_profiles.png"
)

# %% Part VII (Effect of Filter Order on Butterworth Low-Pass Filtering)

fig, axes = plt.subplots(1, 4, figsize=(12, 5))
fig.suptitle("Effect of Filter Order\n on\n Butterworth Low-Pass Filtering ($D_0=30$)")
butterworth_orders = [1, 2, 5, 20]
for order, axis in zip(butterworth_orders, axes.flat):
    butterworth_filtered = functions.frequency_filter(
        img=knee_img,
        filter_name="butterworth",
        d0=30,
        order=order
    )
    axis.imshow(butterworth_filtered, vmin=0, vmax=255)
    axis.set_title(f"$order={order}$")
    axis.axis("off")

fig.savefig(
    OUTPUT_DIR / "butterworth_filter_order_comparison.png"
)

# %% The Last Part

plt.show()