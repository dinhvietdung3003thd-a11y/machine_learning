"""Prediction utilities and CLI for skin cancer binary classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from src import config

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_THRESHOLD = 0.5
_CACHED_PREPROCESSOR: Any = None


def load_optimal_threshold(
    config_path: str | Path = config.THRESHOLD_CONFIG_PATH,
    fallback: float = DEFAULT_THRESHOLD,
) -> float:
    """Load tuned optimal threshold from JSON config, falling back safely to 0.5."""
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        return float(fallback)

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        threshold = float(data["optimal_threshold"])
    except (OSError, ValueError, TypeError, KeyError):
        return float(fallback)

    if not 0.0 <= threshold <= 1.0:
        return float(fallback)

    return threshold


def load_trained_model() -> tf.keras.Model:
    """Load trained Keras model from config.MODEL_PATH."""
    # đánh thức bác sĩ AI 
    model_path = Path(config.MODEL_PATH)
    if not model_path.exists() or not model_path.is_file():
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:  # pragma: no cover - defensive for runtime env/model issues
        raise RuntimeError(f"Failed to load model from {model_path}: {exc}") from exc


def is_multimodal_model(model: tf.keras.Model) -> bool:
    """Return True if the model expects both image_input and meta_input."""
    if isinstance(model.input, dict):
        return "meta_input" in model.input
    return isinstance(model.inputs, list) and len(model.inputs) > 1


def load_meta_preprocessor(
    preprocessor_path: str | Path = config.META_PREPROCESSOR_PATH,
) -> Any:
    """Load fitted scikit-learn ColumnTransformer from models/meta_preprocessor.joblib."""
    global _CACHED_PREPROCESSOR

    path = Path(preprocessor_path)
    if path == Path(config.META_PREPROCESSOR_PATH) and _CACHED_PREPROCESSOR is not None:
        return _CACHED_PREPROCESSOR

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"Metadata preprocessor not found at: {path}. Please run python -m src.train first."
        )

    try:
        preprocessor = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load metadata preprocessor from {path}: {exc}") from exc

    if path == Path(config.META_PREPROCESSOR_PATH):
        _CACHED_PREPROCESSOR = preprocessor
    return preprocessor


def preprocess_metadata(
    age: float | int | str | None = None,
    sex: str | None = "unknown",
    localization: str | None = "unknown",
    preprocessor: Any = None,
) -> np.ndarray:
    """
    Encode optional clinical metadata (age, sex, localization) into a (1, meta_dim) float32 vector
    using the fitted ColumnTransformer. Missing values are handled by its Imputers.
    """
    if age is None or (isinstance(age, str) and age.strip() == ""):
        age_val: float = float("nan")
    else:
        try:
            age_val = float(age)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid age value: {age}") from exc
        if age_val < 0 or age_val > 120:
            raise ValueError(f"Age must be between 0 and 120, got {age_val}")

    sex_val = "unknown" if sex is None or str(sex).strip() == "" else str(sex).strip().lower()
    loc_val = (
        "unknown"
        if localization is None or str(localization).strip() == ""
        else str(localization).strip().lower()
    )

    transformer = preprocessor or load_meta_preprocessor()
    meta_df = pd.DataFrame(
        [{"age": age_val, "sex": sex_val, "localization": loc_val}]
    )
    meta_vector = transformer.transform(meta_df)
    return np.asarray(meta_vector, dtype=np.float32)


def validate_image_path(image_path: str | Path) -> Path:
    """Validate that image path exists and has a supported extension."""
    # như là lễ tân kiểm tra xem khách hàng có mang theo ảnh không, và nếu có thì ảnh đó có hợp lệ không
    if image_path is None:
        raise ValueError("Image path cannot be None.")

    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Provided image path is not a file: {path}")

    extension = path.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(
            f"Unsupported image extension '{extension}'. Supported extensions: {allowed}"
        )

    return path


def preprocess_single_image(image_path: str | Path) -> np.ndarray:
    # như là bộ phận tiền xử lý, chuẩn bị bức ảnh để bác sĩ AI có thể hiểu được
    """Load image and preprocess to match model input pipeline."""
    path = validate_image_path(image_path)

    try:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
            resized_image = rgb_image.resize(config.IMAGE_SIZE)
            image_array = np.asarray(resized_image, dtype=np.float32) / 255.0
    except UnidentifiedImageError as exc:
        raise ValueError(f"File is not a valid image or is corrupted: {path}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to read image file: {path}. Error: {exc}") from exc

    if image_array.shape != (
        config.IMAGE_HEIGHT,
        config.IMAGE_WIDTH,
        config.IMAGE_CHANNELS,
    ):
        raise ValueError(
            "Unexpected preprocessed image shape. "
            f"Got {image_array.shape}, expected "
            f"({config.IMAGE_HEIGHT}, {config.IMAGE_WIDTH}, {config.IMAGE_CHANNELS})."
        )

    return np.expand_dims(image_array, axis=0)


def create_tta_batch(image: np.ndarray | tf.Tensor) -> tf.Tensor:
    """
    Generate 4 Test-Time Augmentation versions of a single preprocessed image:
    1. Original image
    2. Horizontal flip (flip_left_right)
    3. Vertical flip (flip_up_down)
    4. 90-degree rotation (rot90)

    Returns a stacked batch tensor of shape (4, height, width, channels).
    """
    tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    # Ensure tensor is 3D (H, W, C)
    if len(tensor.shape) == 4:
        tensor = tensor[0]

    img_orig = tensor
    img_lr = tf.image.flip_left_right(tensor)
    img_ud = tf.image.flip_up_down(tensor)
    img_rot = tf.image.rot90(tensor, k=1)

    return tf.stack([img_orig, img_lr, img_ud, img_rot], axis=0)


def format_prediction_result(
    malignant_probability: float,
    threshold: float | None = None,
    uncertainty: float = 0.0,
    tta_probabilities: list[float] | None = None,
) -> dict[str, Any]:
    """Convert malignant probability to output dictionary."""
    # Viết phiếu kết quả khám
    if not 0.0 <= malignant_probability <= 1.0:
        raise ValueError(
            "Model probability is out of range [0, 1]: "
            f"{malignant_probability}"
        )

    effective_threshold = load_optimal_threshold() if threshold is None else float(threshold)
    malignant_probability = float(malignant_probability)
    benign_probability = float(1.0 - malignant_probability)

    is_malignant = malignant_probability >= effective_threshold
    label = config.MALIGNANT_LABEL if is_malignant else config.BENIGN_LABEL
    prediction_name = config.CLASS_NAMES[label]
    confidence = malignant_probability if is_malignant else benign_probability

    result = {
        "prediction": prediction_name,
        "label": int(label),
        "confidence": float(confidence),
        "malignant_probability": malignant_probability,
        "benign_probability": benign_probability,
        "threshold": effective_threshold,
        "uncertainty": float(uncertainty),
    }

    if tta_probabilities is not None:
        result["tta_probabilities"] = [float(p) for p in tta_probabilities]

    return result


def predict_image(
    image_path: str | Path,
    model: tf.keras.Model | None = None,
    threshold: float | None = None,
    use_tta: bool = True,
    age: float | int | str | None = None,
    sex: str | None = "unknown",
    localization: str | None = "unknown",
    preprocessor: Any = None,
) -> dict[str, Any]:
    """
    Run end-to-end prediction for a single image (plus optional clinical metadata)
    with Test-Time Augmentation (TTA).
    """
    inference_model = model or load_trained_model()
    image_batch = preprocess_single_image(image_path)
    effective_threshold = load_optimal_threshold() if threshold is None else float(threshold)
    multimodal = is_multimodal_model(inference_model)

    if multimodal:
        meta_vector = preprocess_metadata(
            age=age,
            sex=sex,
            localization=localization,
            preprocessor=preprocessor,
        )

    if use_tta:
        # 1. Tạo batch 4 ảnh bằng Test-Time Augmentation (Gốc, Lật ngang, Lật dọc, Xoay 90 độ)
        tta_images = create_tta_batch(image_batch)

        if multimodal:
            # Nhân bản meta_vector thành batch 4 dòng tương ứng
            tta_meta = np.repeat(meta_vector, 4, axis=0)
            model_inputs: Any = {"image_input": tta_images, "meta_input": tta_meta}
        else:
            model_inputs = tta_images

        # 2. Đưa cả batch 4 mẫu vào model.predict() trong một lần gọi duy nhất
        probabilities = inference_model.predict(model_inputs, verbose=0).reshape(-1)
        if probabilities.size == 0:
            raise RuntimeError("Model returned empty predictions.")

        # 3. Lấy giá trị trung bình (mean) của 4 xác suất
        malignant_probability = float(np.mean(probabilities))

        # 4. Tính độ lệch chuẩn (std) làm thước đo độ bất định (Uncertainty)
        uncertainty = float(np.std(probabilities))
        tta_probs = probabilities.tolist()
    else:
        if multimodal:
            model_inputs = {"image_input": image_batch, "meta_input": meta_vector}
        else:
            model_inputs = image_batch

        probabilities = inference_model.predict(model_inputs, verbose=0).reshape(-1)
        if probabilities.size == 0:
            raise RuntimeError("Model returned empty predictions.")

        malignant_probability = float(np.asarray(probabilities).reshape(-1)[0])
        uncertainty = 0.0
        tta_probs = None

    return format_prediction_result(
        malignant_probability=malignant_probability,
        threshold=effective_threshold,
        uncertainty=uncertainty,
        tta_probabilities=tta_probs,
    )


def main() -> int:
    """CLI entry point for image prediction."""
    parser = argparse.ArgumentParser(description="Skin cancer classification CLI")
    parser.add_argument("image_path", help="Path to skin lesion image")
    parser.add_argument("--age", type=float, default=None, help="Patient age (optional)")
    parser.add_argument("--sex", type=str, default="unknown", help="Patient sex (male/female/unknown)")
    parser.add_argument(
        "--localization",
        type=str,
        default="unknown",
        help="Lesion localization (e.g. back, face, lower extremity, unknown)",
    )
    args = parser.parse_args(sys.argv[1:])

    try:
        result = predict_image(
            args.image_path,
            age=args.age,
            sex=args.sex,
            localization=args.localization,
        )
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    print("Prediction completed successfully.")
    print(
        "Result summary: "
        f"{result['prediction']} (label={result['label']}), "
        f"threshold={result['threshold']:.4f}, "
        f"confidence={result['confidence']:.4f}, "
        f"uncertainty={result['uncertainty']:.4f}"
    )
    print("Detailed result:")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
