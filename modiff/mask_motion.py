"""Shared pairwise motion estimates for frame batches and streamed source editing."""

from functools import lru_cache


@lru_cache(maxsize=1)
def motion_tracking_available():
    """Report whether this worker can run optical flow for the source editor."""
    try:
        verify_motion_tracking()
    except Exception:
        # Native builds can raise cv2.error as well as import/ABI errors.
        # The timeline can still be inspected and manually anchored.
        return False
    return True


def verify_motion_tracking():
    """Exercise the native optical-flow and remap functions used by source edits."""
    import numpy as np

    image = np.zeros((24, 24), dtype=np.uint8)
    field = motion_field(image, image)
    if field is None or field[2].shape != image.shape or field[2].any():
        raise RuntimeError("OpenCV could not track an unchanged frame")


def motion_field(previous, current):
    """Return destination-to-source coordinates and error, or None at a cut."""
    import cv2
    import numpy as np

    delta = np.abs(previous.astype(np.int16) - current.astype(np.int16))
    if np.mean(delta > 48) > 0.70 and delta.mean() > 64:
        return None
    height, width = current.shape
    flow = cv2.calcOpticalFlowFarneback(current, previous, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    x = flow[..., 0] + np.arange(width, dtype=np.float32)
    y = flow[..., 1] + np.arange(height, dtype=np.float32)[:, None]
    predicted = cv2.remap(previous, x, y, cv2.INTER_LINEAR)
    return x, y, np.abs(predicted.astype(np.int16) - current.astype(np.int16))


def advance_mask(mask, field, threshold=127, smooth=0):
    """The score measures appearance agreement within the propagated region."""
    import cv2
    import numpy as np

    if field is None or not mask.any():
        return np.zeros_like(mask), 0.0
    x, y, error = field
    warped = cv2.remap(mask, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if smooth:
        warped = cv2.GaussianBlur(warped, (smooth, smooth), 0)
    region = warped > threshold
    score = 1.0 - float(error[region].mean() / 255.0) if region.any() else 0.0
    return region.astype(np.uint8) * 255, score
