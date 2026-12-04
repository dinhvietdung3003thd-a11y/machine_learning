"""Pre-flight skin-color validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_MIN_SKIN_RATIO = 0.35

# Standard skin color bounds in OpenCV YCrCb space: Cr in [133, 173], Cb in [77, 127]
_YCRCB_SKIN_LOWER = np.array([0, 133, 77], dtype=np.uint8)
_YCRCB_SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)


def _load_bgr_image(image_path_or_array: str | Path | np.ndarray, is_rgb: bool = False) -> np.ndarray:
    """Load an image path (Unicode-safe on Windows) or validate a NumPy array as BGR uint8."""
    if isinstance(image_path_or_array, (str, Path)):
        path = Path(image_path_or_array)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        file_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Could not decode valid image from: {path}")
        return image

    if isinstance(image_path_or_array, np.ndarray):
        arr = image_path_or_array
        if arr.size == 0:
            raise ValueError("Input image array is empty.")

        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected image array with shape (H, W, 3), got {arr.shape}."
            )

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.max(arr))
            if max_val <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        if is_rgb:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        return arr

    raise TypeError(
        "image_path_or_array must be a file path (str | Path) or numpy.ndarray."
    )


def validate_skin_image(
    image_path_or_array: str | Path | np.ndarray,
    min_skin_ratio: float = DEFAULT_MIN_SKIN_RATIO,
    is_rgb: bool = False,
) -> dict[str, Any]:
    """
    Perform fast CPU pre-flight validation on an input image:
    - Skin Color Segmentation in YCrCb space (Cr in [133, 173], Cb in [77, 127]).

    Returns:
        {"is_valid": bool, "reason": str, "skin_ratio": float}
    """
    bgr_image = _load_bgr_image(image_path_or_array, is_rgb=is_rgb)

    # Kiểm tra sắc độ da (Skin Color Segmentation) trong không gian YCrCb
    ycrcb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, _YCRCB_SKIN_LOWER, _YCRCB_SKIN_UPPER)
    skin_ratio = float(np.count_nonzero(skin_mask) / skin_mask.size)

    if skin_ratio < min_skin_ratio:
        return {
            "is_valid": False,
            "reason": "Không nhận diện được vùng da hợp lệ.",
            "skin_ratio": skin_ratio,
        }

    return {
        "is_valid": True,
        "reason": "Ảnh hợp lệ.",
        "skin_ratio": skin_ratio,
    }
