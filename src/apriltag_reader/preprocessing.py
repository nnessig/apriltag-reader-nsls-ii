"""Image preprocessing helpers."""

import cv2
import numpy as np


def apply_clahe(gray, clip_limit=3.0, grid=(8, 8)):
    """Boost local contrast with CLAHE.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        8-bit gray image.
    clip_limit : float, default 3.0
        How much contrast may be added in each tile.
    grid : tuple of int, default (8, 8)
        Number of tiles across and down.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        The enhanced image.
    """
    # Improve local contrast using CLAHE
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    return clahe.apply(gray)


def unsharp_mask(gray, amount=1.0, radius=3.0):
    """Sharpen an image with an unsharp mask.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        8-bit gray image.
    amount : float, default 1.0
        How strongly the detail is added back.
    radius : float, default 3.0
        Size of the blur in pixels.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        The sharpened uint8 image.
    """
    # Sharpen the grayscale image using an unsharp mask
    blur = cv2.GaussianBlur(gray, (0, 0), radius)
    sharp = cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def preprocess(img_bgr, use_clahe, use_sharpen, upscale=1.0):
    """Turn a camera frame into the 8-bit gray image the detector needs.

    Parameters
    ----------
    img_bgr : numpy.ndarray, shape (H, W) or (H, W, 3)
        Gray or color (BGR order) frame, 8 or 16 bit. A frame shaped (H, W, 1) must be reduced
        to (H, W) first. The input is not changed.
    use_clahe : bool
        Boost local contrast, after any resize.
    use_sharpen : bool
        Sharpen, after any resize and contrast boost.
    upscale : float, default 1.0
        Resize factor: 1.0 means no resize, above 1 enlarges and below 1 shrinks.

    Returns
    -------
    numpy.ndarray, shape (int(H * upscale), int(W * upscale))
        Contiguous uint8 gray image. Pixel positions found on it must be divided by `upscale` to
        match the original frame.
    """
    # Convert image to grayscale if it is still in color
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr.copy()

    # The detector only accepts 8-bit images, so bring 16-bit frames down to 8-bit
    if gray.dtype == np.uint16:
        gray = (gray >> 8).astype(np.uint8)

    # Optionally upscale or downscale before detection to help with small tags
    if upscale and upscale != 1.0:
        h, w = gray.shape[:2]
        interp = cv2.INTER_CUBIC if upscale > 1.0 else cv2.INTER_AREA
        gray = cv2.resize(gray, (int(w * upscale), int(h * upscale)), interpolation=interp)

    # Optionally apply contrast enhancement
    if use_clahe:
        gray = apply_clahe(gray, clip_limit=3.0, grid=(8, 8))

    # Optionally sharpen the image
    if use_sharpen:
        gray = unsharp_mask(gray, amount=1.0, radius=1.5)

    gray = np.ascontiguousarray(gray)

    return gray


def canny_edges(gray):
    """Find the edges of an image, for debug output.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        8-bit gray image.

    Returns
    -------
    numpy.ndarray, shape (H, W)
        uint8 edge map: 255 on an edge and 0 elsewhere. The edges are thickened by one pixel.
    """
    # Compute an edge image for quick debugging
    edges = cv2.Canny(gray, 60, 180)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    return edges
