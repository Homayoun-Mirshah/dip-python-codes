import numpy as np

## Question 1 ##
def zero_padding(img, row, col):
    img = img.astype(np.float64)
    img_rows, img_cols = np.shape(img)

    padded_img = np.zeros((img_rows + row, img_cols + col), dtype=np.float64)
    padded_img[0:img_rows,0:img_cols] = img
    return padded_img

def centering(img, shift_x=0, shift_y=0):
    img_rows, img_cols = np.shape(img)
    rows = np.arange(img_rows)
    cols = np.arange(img_cols)

    mask = np.sum(np.meshgrid(rows, cols, indexing="ij"), axis=0)
    mask = (-1) ** ((mask - shift_x - shift_y) % 2)

    centered_img = img * mask
    return centered_img

def distance_matrix(spectrum, center=None):
    spec_rows, spec_cols = np.shape(spectrum)
    rows = np.arange(spec_rows)
    cols = np.arange(spec_cols)
    rows, cols = np.meshgrid(rows, cols, indexing="ij")

    center_row = spec_rows // 2 if center is None else center[0]
    center_col = spec_cols // 2 if center is None else center[1]

    distance = np.sqrt((rows - center_row) ** 2 + (cols - center_col) ** 2)

    return distance

def ideal_filter(distance, d0, low_pass=True):
    filter_mask = np.where(distance <= d0, 1, 0)
    filter_mask = filter_mask if low_pass else 1 - filter_mask
    return filter_mask

def gaussian_filter(distance, d0, low_pass=True):
    if d0 <= 0:
        raise ValueError("d0 must be positive")

    filter_mask = np.exp((- distance ** 2) / (2 * (d0 ** 2)))
    filter_mask = filter_mask if low_pass else 1 - filter_mask
    return filter_mask

def butterworth_filter(distance, d0, order, low_pass=True):
    if d0 <= 0:
        raise ValueError("d0 must be positive")
    if order <= 0 or int(order) != order:
        raise ValueError("order must be a positive integer")

    filter_mask = np.divide(1, 1 + np.pow(distance / d0, 2 * order))
    filter_mask = filter_mask if low_pass else 1 - filter_mask
    return filter_mask

def frequency_filter(img, filter_name, d0, order=2,
                     low_pass=True, padding_mode="constant"):
    img = img.astype(np.float64)
    img_rows, img_cols = np.shape(img)
    if padding_mode == "constant":
        padded_img = zero_padding(img, img_rows, img_cols)
    else:
        padded_img = np.pad(img,((0, img_rows), (0, img_cols)), mode=padding_mode)

    centered_img = centering(padded_img)
    spectrum = np.fft.fft2(centered_img)
    distance = distance_matrix(spectrum)

    match filter_name.lower():
        case "gaussian":
            transfer_function = gaussian_filter(distance, d0, low_pass=low_pass)
        case "butterworth":
            transfer_function = butterworth_filter(distance, d0, order, low_pass=low_pass)
        case "ideal":
            transfer_function = ideal_filter(distance, d0, low_pass=low_pass)
        case _:
            raise ValueError("Unknown filter type")

    filtered_spectrum = transfer_function * spectrum

    filtered_img = np.fft.ifft2(filtered_spectrum)
    filtered_img = np.real(filtered_img)
    decentered_img = centering(filtered_img)
    cropped_img = decentered_img[:img_rows, :img_cols]

    return cropped_img

def minmax_normalize(img):
    img = img.astype(np.float64)
    min_val = np.min(img)
    max_val = np.max(img)
    if min_val == max_val:
        normalized_img = np.full_like(img, 255)
    else:
        normalized_img = 255 * (img - min_val) / (max_val - min_val)
    return normalized_img

## Question 2 ##
def dft_matrix(n):
    indices = np.arange(n)
    m_indices, n_indices = np.meshgrid(indices, indices, indexing="ij")
    matrix = np.exp(-2j * np.pi * m_indices * n_indices / n)
    
    return matrix

def dft_1d(signal, direction="row_wise", inverse=False):
    rows, cols = np.shape(signal)
    if direction == "row_wise":
        matrix = dft_matrix(cols) if not inverse else np.conjugate(dft_matrix(cols)) / cols
        result = signal @ matrix
    elif direction == "col_wise":
        matrix = dft_matrix(rows) if not inverse else np.conjugate(dft_matrix(rows)) / rows
        result = matrix @ signal
    else:
        raise ValueError("Unknown direction")

    return result

def dft_2d(img, inverse=False):
    row_wise_dft = dft_1d(img, direction="row_wise", inverse=inverse)
    col_wise_dft = dft_1d(row_wise_dft, direction="col_wise", inverse=inverse)

    return col_wise_dft


## Question 3 ##

def laplacian_filter(img):
    img_rows, img_cols = np.shape(img)

    #padded_img = zero_padding(img, img_rows, img_cols)
    pad_width = ((0, img_rows), (0, img_cols))
    padded_img = np.pad(img, pad_width, mode="symmetric")

    centered_img = centering(padded_img)
    img_spectrum = np.fft.fft2(centered_img)

    laplacian_mask = - (2 * np.pi * distance_matrix(img_spectrum)) ** 2
    filtered_spectrum = laplacian_mask * img_spectrum

    filtered_img = np.real(np.fft.ifft2(filtered_spectrum))
    decentered_img = centering(filtered_img)
    cropped_img = decentered_img[:img.shape[0], :img.shape[1]]

    return cropped_img

def normalized_distance_matrix(spectrum):
    spec_rows, spec_cols = np.shape(spectrum)
    rows = np.arange(spec_rows)
    cols = np.arange(spec_cols)

    row_wise_grid, col_wise_grid = np.meshgrid(rows, cols, indexing="ij")
    distance = np.sqrt(
        (row_wise_grid / spec_rows - 0.5) ** 2 +
        (col_wise_grid / spec_cols - 0.5) ** 2
    )
    return distance

def gaussian_degradation(spectrum, sigma):
    distance = normalized_distance_matrix(spectrum)
    transfer_function = np.exp(
        - 2 * ((np.pi * sigma * distance) ** 2)
    )

    return transfer_function

def inverse_filter(img, sigma, max_radius=None, order=2, padding_mode="constant"):

    img = img.astype(np.float64)
    img_rows, img_cols = np.shape(img)

    if padding_mode == "constant":
        padded_img = zero_padding(img, img_rows, img_cols)
    else:
        padded_img = np.pad(img,((0, img_rows), (0, img_cols)), mode=padding_mode)

    centered_img = centering(padded_img)
    img_spectrum = np.fft.fft2(centered_img)
    degradation_function = gaussian_degradation(img_spectrum, sigma)

    if max_radius is None:
        transfer_function = 1 / degradation_function
    elif max_radius <= 0:
            raise ValueError("max_radius must be positive")
    else:
        distance = distance_matrix(img_spectrum)
        mask = distance <= max_radius
        butterworth = butterworth_filter(distance, d0=0.7 * max_radius, order=order)

        transfer_function = np.zeros_like(degradation_function)

        np.divide(
            butterworth,
            degradation_function,
            out=transfer_function,
            where=mask
        )

    filtered_spectrum = transfer_function * img_spectrum

    filtered_img = np.real(np.fft.ifft2(filtered_spectrum))
    decentered_img = centering(filtered_img)
    cropped_img = decentered_img[:img.shape[0], :img.shape[1]]

    return cropped_img, transfer_function

def wiener_filter(img, sigma, k=0, padding_mode="constant"):
    if k < 0:
        raise ValueError("k cannot be negative")

    img = img.astype(np.float64)
    img_rows, img_cols = np.shape(img)

    if padding_mode == "constant":
        padded_img = zero_padding(img, img_rows, img_cols)
    else:
        padded_img = np.pad(img,((0, img_rows), (0, img_cols)), mode=padding_mode)

    centered_img = centering(padded_img)
    img_spectrum = np.fft.fft2(centered_img)
    degradation_function = gaussian_degradation(img_spectrum, sigma)

    wiener_transfer_function = (np.conjugate(degradation_function) /
                                (np.abs(degradation_function) ** 2 + k))

    filtered_spectrum = wiener_transfer_function * img_spectrum

    filtered_img = np.real(np.fft.ifft2(filtered_spectrum))
    decentered_img = centering(filtered_img)
    cropped_img = decentered_img[:img.shape[0], :img.shape[1]]

    return cropped_img, wiener_transfer_function

## Question 4 ##

def notch_filter(spectrum, filter_name, d0, centers, is_centers_relative=False, filter_type="reject", order=2):
    transfer_function = np.ones_like(spectrum, dtype=np.float64)
    centers = centers + np.array(spectrum.shape) // 2 if is_centers_relative else centers

    for center in centers:
        distance = distance_matrix(spectrum, center)

        match filter_name:
            case "gaussian":
                highpass_filter = gaussian_filter(distance, d0, low_pass=False)
            case "butterworth":
                highpass_filter = butterworth_filter(distance, d0, order, low_pass=False)
            case "ideal":
                highpass_filter = ideal_filter(distance, d0, low_pass=False)
            case _:
                raise ValueError("Unknown filter type")
        transfer_function *= highpass_filter

    match filter_type:
        case "reject":
            pass
        case "pass":
            transfer_function = 1 - transfer_function
        case _:
            raise ValueError("Unknown filter type")


    return transfer_function

def band_filter(spectrum, filter_name, thickness, radii, filter_type="reject", order=2):
    transfer_function = np.ones_like(spectrum, dtype=np.float64)
    distance = distance_matrix(spectrum)

    for radius in radii:
        r_out = radius + thickness / 2
        r_in = max(radius - thickness / 2, 0)
        match filter_name:
            case "gaussian":
                highpass = gaussian_filter(
                    distance = distance,
                    d0 = r_out,
                    low_pass = False
                )
                lowpass = 0 if r_in == 0 else gaussian_filter(
                    distance = distance,
                    d0 =radius - thickness / 2,
                    low_pass = True
                )
            case "butterworth":
                highpass = butterworth_filter(
                    distance = distance,
                    d0 = r_out,
                    order = order,
                    low_pass = False
                )
                lowpass = 0 if r_in == 0 else butterworth_filter(
                    distance = distance,
                    d0 =radius - thickness / 2,
                    order = order,
                    low_pass = True
                )
            case "ideal":
                highpass = ideal_filter(
                    distance = distance,
                    d0 = r_out,
                    low_pass = False
                )
                lowpass = 0 if r_in == 0 else ideal_filter(
                    distance = distance,
                    d0 =radius - thickness / 2,
                    low_pass = True
                )
            case _:
                raise ValueError("Unknown filter type")
        transfer_function *= (highpass + lowpass)

    match filter_type:
        case "reject":
            pass
        case "pass":
            transfer_function = 1 - transfer_function
        case _:
            raise ValueError("Unknown filter type")

    return transfer_function