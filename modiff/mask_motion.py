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


def advance_source_outline(mask, field, previous, current, region):
    """Prefer an unambiguous near-exact translation of a small picked subject.

    Dense flow can fold a flat, textureless interior even when its edges
    translate together. Match a bounded neighbourhood including the boundary.
    Keep legacy, deforming, ambiguous and cut behaviour on the flow path.
    """
    if field is not None and previous is not None and region.get("matchOutline") is True:
        import cv2
        import numpy as np

        x, y, w, h = cv2.boundingRect(mask)
        height, width = current.shape
        left, top = max(0, x - 3), max(0, y - 3)
        right, bottom = min(width, x + w + 3), min(height, y + h + 3)
        if 6 <= min(w, h) and w * h <= 262144:
            patch = previous[top:bottom, left:right]
            if patch.std() >= 12:
                sx, sy = max(0, left - 12), max(0, top - 12)
                search = current[sy:bottom + 12, sx:right + 12]
                scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(scores)
                if score >= .995 and np.count_nonzero(scores >= score - .002) == 1:
                    matrix = np.float32([[1, 0, sx + u - left], [0, 1, sy + v - top]])
                    return cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST), score
    return advance_mask(mask, field)
