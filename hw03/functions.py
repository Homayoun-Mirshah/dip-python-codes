
import cv2
import numpy as np

from hw03.component import Component


def opening(image, kernel, iterations=1):
    eroded_img = cv2.erode(image, kernel, iterations = iterations)
    opened_img = cv2.dilate(eroded_img, kernel, iterations = iterations)
    return opened_img

def closing(image, kernel, iterations=1):
    dilated_img = cv2.dilate(image, kernel, iterations = iterations)
    closed_img = cv2.erode(dilated_img, kernel, iterations = iterations)
    return closed_img

def geodesic_dilation(binary_image, marker, kernel):
    while True:
        dilated_marker = cv2.dilate(marker, kernel)
        new_marker = np.multiply(dilated_marker, binary_image)

        if np.array_equal(marker, new_marker):
            return new_marker

        marker = new_marker


def connected_components(image, threshold=0, connectivity=8):
    components = []
    img_rows, img_cols = np.shape(image)
    binary_image = np.where(image > threshold, 1, 0).astype(np.uint8)

    match connectivity:
        case 4:
            kernel = np.array(
                [
                    [0, 1, 0],
                    [1, 1, 1],
                    [0, 1, 0]
                ],
                dtype=np.uint8
            )
        case 8:
            kernel = np.ones((3, 3), np.uint8)
        case _:
            raise ValueError("Connectivity must be either 4 or 8")


    for img_row in range(img_rows):
        for img_col in range(img_cols):
            if binary_image[img_row, img_col] == 1:
                marker = np.zeros_like(binary_image)
                marker[img_row, img_col] = 1

                binary_component_img = geodesic_dilation(
                    binary_image=binary_image,
                    marker=marker,
                    kernel=kernel
                )
                binary_image -= binary_component_img

                component_img = binary_component_img * 255
                components.append(
                    Component(img=component_img)
                )
    return components

def get_skeletons_layers(image, kernel_size=3, kernel_shape="square"):
    eroded_images = []
    skeletons = []
    binary_img = np.where(image > 0, 1, 0).astype(np.uint8)
    zero_img = np.zeros_like(binary_img)

    if type(kernel_size) != int or kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError("Kernel size must be an odd integer")

    match kernel_shape:
        case "square":
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (kernel_size, kernel_size)
            )
        case "circle":
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size)
            )
        case "cross":
            kernel = cv2.getStructuringElement(
                cv2.MORPH_CROSS,
                (kernel_size, kernel_size)
            )
        case _:
            raise ValueError(
                "The kernel shape must be one of the following:\n"
                "'circle', 'square', or 'cross'"
            )

    k=0

    while True:
        img = eroded_images[-1] if eroded_images else binary_img

        eroded_img = img if k == 0 else cv2.erode(img, kernel, iterations = 1)
        eroded_images.append(eroded_img)
        skeletons.append(
            np.subtract(eroded_img, opening(eroded_img, kernel))
        )
        k += 1
        if np.array_equal(eroded_img, zero_img):
            return eroded_images, skeletons


def skeletonize(image, kernel_size=3, kernel_shape="square"):
    skeletons = get_skeletons_layers(
        image=image,
        kernel_size=kernel_size,
        kernel_shape=kernel_shape
    )[1]
    skeleton = np.stack(skeletons, axis=0)

    return np.bitwise_or.reduce(skeleton, axis=0)

def hit_or_miss(image, pattern, threshold=0):
    sgn_img = np.where(image > threshold, 1, -1).astype(np.float32)
    padded_img = np.pad(sgn_img, 1, constant_values=-1)
    pattern = pattern.astype(np.float32)

    number_of_pattern_pixels = np.count_nonzero(pattern)
    filtered_img = cv2.filter2D(
        src=padded_img,
        ddepth=cv2.CV_32F,
        kernel=pattern
    )

    unpadded_img = filtered_img[1:-1, 1:-1]

    return np.where(unpadded_img == number_of_pattern_pixels, 1, 0 ).astype(np.uint8)

def thinning(image):
    binary_img = np.where(image > 0, 1, 0).astype(np.uint8)
    images = [binary_img]

    patterns = np.array(
        [
            [
                [1, 1, -1],
                [1, 1, 0],
                [-1, 0, 0]
            ],
            [
                [1, 1, 1],
                [-1, 1, -1],
                [0, 0, 0]
            ],
            [
                [-1, 1, 1],
                [0, 1, 1],
                [0, 0, -1]
            ],
            [
                [0, -1, 1],
                [0, 1, 1],
                [0, -1, 1]
            ],
            [
                [0, 0, -1],
                [0, 1, 1],
                [-1, 1, 1]
            ],
            [
                [0, 0, 0],
                [-1, 1, -1],
                [1, 1, 1]
            ],
            [
                [-1, 0, 0],
                [1, 1, 0],
                [1, 1, -1]
            ],
            [
                [1, -1, 0],
                [1, 1, 0],
                [1, -1, 0]
            ]
        ]
    )
    while True:
        for pattern in patterns:
            mathes = hit_or_miss(images[-1], pattern)
            thinned_img = np.subtract(images[-1], mathes)
            images.append(thinned_img)

        if np.array_equal(images[-1], images[0]):
            return images[-1]
        else:
            images = [images[-1]]


def get_neighbors(image):
    p = np.pad(image, 1, mode="constant")

    p2 = p[:-2, 1:-1]
    p3 = p[:-2, 2:]
    p4 = p[1:-1, 2:]
    p5 = p[2:, 2:]
    p6 = p[2:, 1:-1]
    p7 = p[2:, :-2]
    p8 = p[1:-1, :-2]
    p9 = p[:-2, :-2]

    return p2, p3, p4, p5, p6, p7, p8, p9

def zhang_suen(image):
    binary_img = np.where(image > 0, 1, 0).astype(np.uint8)

    while True:
        removed = 0

        for step in range(2):
            p2, p3, p4, p5, p6, p7, p8, p9 = get_neighbors(binary_img)

            # Number of foreground neighbors
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

            # Number of 0 -> 1 transitions
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1))
                + ((p4 == 0) & (p5 == 1))
                + ((p5 == 0) & (p6 == 1))
                + ((p6 == 0) & (p7 == 1))
                + ((p7 == 0) & (p8 == 1))
                + ((p8 == 0) & (p9 == 1))
                + ((p9 == 0) & (p2 == 1))
            )

            # Conditions common to both steps
            mask = (
                (binary_img == 1)
                & (B >= 2)
                & (B <= 6)
                & (A == 1)
            )

            if step == 0:
                mask &= (p2 * p4 * p6 == 0)
                mask &= (p4 * p6 * p8 == 0)

            else:
                mask &= (p2 * p4 * p8 == 0)
                mask &= (p2 * p6 * p8 == 0)

            # Remove all selected pixels together
            removed += np.count_nonzero(mask)
            binary_img[mask] = 0

        if removed == 0:
            break

    return binary_img

def detect_endpoints_junctions(skeleton):
    binary_img = np.where(skeleton > 0, 1, 0).astype(np.uint8)

    p2, p3, p4, p5, p6, p7, p8, p9 = get_neighbors(binary_img)

    B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

    A = (
        ((p2 == 0) & (p3 == 1)).astype(np.uint8)
        + ((p3 == 0) & (p4 == 1))
        + ((p4 == 0) & (p5 == 1))
        + ((p5 == 0) & (p6 == 1))
        + ((p6 == 0) & (p7 == 1))
        + ((p7 == 0) & (p8 == 1))
        + ((p8 == 0) & (p9 == 1))
        + ((p9 == 0) & (p2 == 1))
    )

    endpoints = (binary_img == 1) & (B == 1)
    junctions = (binary_img == 1) & (A >= 3)

    return endpoints, junctions


def pruning(skeleton):
    skeleton = np.where(skeleton > 0, 1, 0).astype(np.uint8)
    endpoint_mask, junction_mask = detect_endpoints_junctions(skeleton)
    kernel = np.ones((3, 3), dtype=np.uint8)

    end_points = zip(*np.where(endpoint_mask))

    valid_branches = []

    for end_point in end_points:
        marker = np.zeros_like(skeleton)
        marker[end_point] = 1

        for i in range(29):
            new_marker = cv2.dilate(marker, kernel)
            new_marker = new_marker * skeleton

            if np.any(new_marker * junction_mask):
                valid_branches.append(marker)

                break

            marker = new_marker

    if valid_branches:
        valid_branches_map = np.bitwise_or.reduce(np.stack(valid_branches), axis=0)
        skeleton = np.subtract(skeleton, valid_branches_map)

    return skeleton
