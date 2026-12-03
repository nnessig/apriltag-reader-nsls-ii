"""Drawing helpers and debug image output."""

import cv2


def draw_detections(gray, detections, color=(0, 255, 0)):
    """Mark each detected tag on a copy of the image.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        The 8-bit gray image the tags were detected on. It is not changed.
    detections : iterable
        Detections from `detect_tags`. Each needs ``corners`` (4 by 2, pixels), ``center`` (2,
        pixels) and ``tag_id``.
    color : tuple of int, default (0, 255, 0)
        Outline color as (blue, green, red).

    Returns
    -------
    numpy.ndarray, shape (H, W, 3)
        BGR image with each tag outlined, a red dot at its center and its ID written next to it.
    """
    # Draw tag outlines, centers, and IDs on a grayscale image
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for d in detections:
        pts = d.corners.astype(int)

        # Draw the tag border
        for i in range(4):
            pt1 = tuple(pts[i])
            pt2 = tuple(pts[(i + 1) % 4])
            cv2.line(out, pt1, pt2, color, 2)

        # Draw the center point and tag ID label
        center = tuple(d.center.astype(int))
        cv2.circle(out, center, 3, (0, 0, 255), -1)
        cv2.putText(
            out,
            f"ID:{d.tag_id}",
            (center[0] + 6, center[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 30, 255),
            1,
            cv2.LINE_AA,
        )

    return out


def draw_edges_overlay(gray, edges):
    """Draw the edge pixels in yellow on a copy of the image.

    Parameters
    ----------
    gray : numpy.ndarray, shape (H, W)
        8-bit gray image. It is not changed.
    edges : numpy.ndarray, shape (H, W)
        Edge map from `canny_edges`. Every pixel where it is non-zero is colored.

    Returns
    -------
    numpy.ndarray, shape (H, W, 3)
        BGR image with the edges in yellow, (0, 255, 255).
    """
    # Overlay detected edges on top of the grayscale image
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out[edges > 0] = (0, 255, 255)
    return out


def write_debug_images(base, gray, edges, overlay, edges_overlay):
    """Save the debug pictures as PNG files.

    Parameters
    ----------
    base : str
        Path prefix of the files, so ``out/tag`` gives ``out/tag_gray.png`` and so on.
    gray : numpy.ndarray
        The preprocessed gray image.
    edges : numpy.ndarray
        Not used.
    overlay : numpy.ndarray
        Color image from `draw_detections`.
    edges_overlay : numpy.ndarray
        Color image from `draw_edges_overlay`.

    Returns
    -------
    list of str
        ``[<base>_gray.png, <base>_overlay.png, <base>_edges_overlay.png]``.

    Notes
    -----
    Files with the same name are overwritten. The folder must already exist: if it does not,
    nothing is written and the paths are still returned, because the result of each write is not
    checked.
    """
    # Save the grayscale image, detection overlay, and edge overlay
    cv2.imwrite(f"{base}_gray.png", gray)
    cv2.imwrite(f"{base}_overlay.png", overlay)
    cv2.imwrite(f"{base}_edges_overlay.png", edges_overlay)

    return [f"{base}_gray.png", f"{base}_overlay.png", f"{base}_edges_overlay.png"]
