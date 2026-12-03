import numpy as np


def largest_nonblack_roi(image: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the largest axis-aligned rectangle without fully black pixels."""
    if image.ndim == 2:
        valid = image != 0
    elif image.ndim == 3:
        valid = np.any(image != 0, axis=2)
    else:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}.")

    height, width = valid.shape
    heights = np.zeros(width, dtype=np.int32)
    best_area = 0
    best_bounds = None

    for row in range(height):
        heights = np.where(valid[row], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for col in range(width + 1):
            current_height = int(heights[col]) if col < width else 0
            start = col
            while stack and stack[-1][1] > current_height:
                start, rectangle_height = stack.pop()
                area = rectangle_height * (col - start)
                if area > best_area:
                    best_area = area
                    best_bounds = (
                        (row - rectangle_height + 1, row + 1),
                        (start, col),
                    )
            if not stack or stack[-1][1] < current_height:
                stack.append((start, current_height))

    if best_bounds is None:
        raise ValueError("Could not find a non-black rectangular ROI in the image.")
    return best_bounds
