"""Grad-CAM utilities for skin cancer model explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from src import config
from src.predict import (
    is_multimodal_model,
    load_trained_model,
    preprocess_metadata,
    preprocess_single_image,
)


def load_model_for_gradcam(model: tf.keras.Model | None = None) -> tf.keras.Model:
    """Return provided model or load trained model from disk."""
    return model or load_trained_model()


def _find_last_conv_layer_recursive(model: tf.keras.Model):
    """Recursively search the last convolution-compatible layer in reverse order."""
    conv_types = (
        tf.keras.layers.Conv2D,
        tf.keras.layers.DepthwiseConv2D,
        tf.keras.layers.SeparableConv2D,
    )

    for layer in reversed(model.layers):
        if isinstance(layer, conv_types):
            return layer

        if isinstance(layer, tf.keras.Model):
            nested_match = _find_last_conv_layer_recursive(layer)
            if nested_match is not None:
                return nested_match

    return None


def find_last_conv_layer(model: tf.keras.Model):
    """Find final convolution layer, including inside nested models."""
    conv_layer = _find_last_conv_layer_recursive(model)
    if conv_layer is None:
        raise ValueError("No convolutional layer found for Grad-CAM generation.")
    return conv_layer


def _find_nested_backbone_model(model: tf.keras.Model) -> tf.keras.Model | None:
    """Return the deepest nested model layer (e.g., MobileNetV2 backbone)."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            return layer
    return None


def preprocess_image_for_gradcam(image_path: str | Path) -> np.ndarray:
    """Preprocess image exactly like prediction pipeline."""
    return preprocess_single_image(image_path)


def _compute_gradcam_pp_heatmap(
    conv_outputs: tf.Tensor,
    grads: tf.Tensor,
    grads_2: tf.Tensor | None,
    grads_3: tf.Tensor | None,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute normalized Grad-CAM++ heatmap from 1st, 2nd, and 3rd order gradients."""
    conv_output = conv_outputs[0]

    if grads_2 is not None and grads_3 is not None:
        # Tổng không gian sum_{a,b}(A_{ab}^k * d^3 y^c / d(A^k)^3), giữ nguyên chiều
        global_sum = tf.reduce_sum(conv_outputs * grads_3, axis=(1, 2), keepdims=True)
        alpha_denom = 2.0 * grads_2 + global_sum
        # Tránh chia cho 0 / NaN bằng hằng số epsilon = 1e-8
        safe_denom = alpha_denom + tf.where(alpha_denom >= 0.0, epsilon, -epsilon)
        alphas = tf.where(grads_2 != 0.0, grads_2 / safe_denom, 0.0)

        # Trọng số kênh theo Grad-CAM++: w_k^c = sum_{i,j} alpha_{ij}^{kc} * ReLU(d y^c / d A_{ij}^k)
        positive_grads = tf.maximum(grads, 0.0)
        weights = tf.reduce_sum(alphas * positive_grads, axis=(1, 2))[0]
        heatmap = tf.reduce_sum(conv_output * weights[tf.newaxis, tf.newaxis, :], axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
    else:
        heatmap = tf.zeros(conv_output.shape[:2], dtype=tf.float32)

    max_value = tf.reduce_max(heatmap)
    if float(max_value.numpy()) <= 0.0:
        # Fallback về trọng số Grad-CAM chuẩn nếu đạo hàm bậc 2 triệt tiêu hoàn toàn (ví dụ tại p = 0.5)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_output * pooled_grads[tf.newaxis, tf.newaxis, :], axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_value = tf.reduce_max(heatmap)
        if float(max_value.numpy()) <= 0.0:
            return np.zeros(heatmap.shape, dtype=np.float32)

    heatmap = heatmap / max_value
    return np.nan_to_num(heatmap.numpy(), nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def _forward_multimodal_from_conv(
    model: tf.keras.Model,
    conv_outputs: tf.Tensor,
    meta_tensor: tf.Tensor,
) -> tf.Tensor:
    """Evaluate downstream CNN, MLP, and Fusion branches from MobileNetV2 conv_outputs."""
    # Nhánh Ảnh (CNN head)
    img_x = model.get_layer("img_gap")(conv_outputs)
    img_x = model.get_layer("img_dropout")(img_x, training=False)
    img_branch = model.get_layer("img_dense")(img_x)

    # Nhánh Metadata (MLP head)
    meta_x = model.get_layer("meta_dense_1")(meta_tensor)
    meta_x = model.get_layer("meta_bn")(meta_x, training=False)
    meta_x = model.get_layer("meta_dropout")(meta_x, training=False)
    meta_branch = model.get_layer("meta_dense_2")(meta_x)

    # Hợp nhất (Fusion head)
    fused = model.get_layer("fusion_concat")([img_branch, meta_branch])
    fused = model.get_layer("fusion_dense")(fused)
    fused = model.get_layer("fusion_dropout")(fused, training=False)
    return model.get_layer("output")(fused)


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str | None = None,
    meta_vector: np.ndarray | tf.Tensor | None = None,
) -> np.ndarray:
    """Generate normalized Grad-CAM++ heatmap in [0, 1] for single- or multi-modal models."""
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    multimodal = is_multimodal_model(model)

    meta_tensor: tf.Tensor | None = None
    if multimodal:
        if meta_vector is None:
            meta_arr = preprocess_metadata()
        else:
            meta_arr = np.asarray(meta_vector, dtype=np.float32)
            if meta_arr.ndim == 1:
                meta_arr = np.expand_dims(meta_arr, axis=0)
        meta_tensor = tf.convert_to_tensor(meta_arr, dtype=tf.float32)

    # Xác định backbone MobileNetV2 (layer 4D)
    backbone_idx = None
    if last_conv_layer_name is None:
        for idx, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.Model) or (
                hasattr(layer, "output_shape") and len(getattr(layer, "output_shape", ())) == 4
            ):
                backbone_idx = idx

    if multimodal and backbone_idx is not None and meta_tensor is not None:
        base_model = model.layers[backbone_idx]

        with tf.GradientTape() as tape3:
            with tf.GradientTape() as tape2:
                with tf.GradientTape() as tape1:
                    conv_outputs = base_model(img_tensor, training=False)
                    tape1.watch(conv_outputs)
                    tape2.watch(conv_outputs)
                    tape3.watch(conv_outputs)

                    predictions = _forward_multimodal_from_conv(
                        model=model,
                        conv_outputs=conv_outputs,
                        meta_tensor=meta_tensor,
                    )
                    class_channel = (
                        predictions[:, 0] if predictions.shape.rank == 2 else predictions
                    )

                grads = tape1.gradient(class_channel, conv_outputs)
            grads_2 = tape2.gradient(grads, conv_outputs) if grads is not None else None
        grads_3 = tape3.gradient(grads_2, conv_outputs) if grads_2 is not None else None
    elif backbone_idx is not None:
        base_model = model.layers[backbone_idx]
        classifier_layers = model.layers[backbone_idx + 1:]

        with tf.GradientTape() as tape3:
            with tf.GradientTape() as tape2:
                with tf.GradientTape() as tape1:
                    conv_outputs = base_model(img_tensor, training=False)
                    tape1.watch(conv_outputs)
                    tape2.watch(conv_outputs)
                    tape3.watch(conv_outputs)

                    x = conv_outputs
                    for layer in classifier_layers:
                        x = layer(x, training=False)
                    predictions = x

                    if predictions.shape.rank == 2:
                        class_channel = predictions[:, 0]
                    elif predictions.shape.rank == 1:
                        class_channel = predictions
                    else:
                        raise ValueError(f"Unsupported model output shape: {predictions.shape}")

                grads = tape1.gradient(class_channel, conv_outputs)
            grads_2 = tape2.gradient(grads, conv_outputs) if grads is not None else None
        grads_3 = tape3.gradient(grads_2, conv_outputs) if grads_2 is not None else None
    else:
        # Fallback cho mô hình phẳng hoặc khi chỉ định tường minh last_conv_layer_name
        target_layer = (
            model.get_layer(last_conv_layer_name)
            if last_conv_layer_name
            else find_last_conv_layer(model)
        )
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )
        grad_inputs: Any = (
            {"image_input": img_tensor, "meta_input": meta_tensor}
            if multimodal and meta_tensor is not None
            else img_tensor
        )
        with tf.GradientTape() as tape3:
            with tf.GradientTape() as tape2:
                with tf.GradientTape() as tape1:
                    conv_outputs, predictions = grad_model(grad_inputs, training=False)
                    tape1.watch(conv_outputs)
                    tape2.watch(conv_outputs)
                    tape3.watch(conv_outputs)
                    class_channel = (
                        predictions[:, 0] if predictions.shape.rank == 2 else predictions
                    )
                grads = tape1.gradient(class_channel, conv_outputs)
            grads_2 = tape2.gradient(grads, conv_outputs) if grads is not None else None
        grads_3 = tape3.gradient(grads_2, conv_outputs) if grads_2 is not None else None

    if grads is None:
        raise RuntimeError("Failed to compute gradients for Grad-CAM++.")

    return _compute_gradcam_pp_heatmap(
        conv_outputs=conv_outputs,
        grads=grads,
        grads_2=grads_2,
        grads_3=grads_3,
        epsilon=1e-8,
    )


def _apply_medical_colormap(heatmap_uint8: np.ndarray) -> np.ndarray:
    """Apply medical-grade TURBO colormap and convert BGR -> RGB."""
    colormap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colormap_bgr, cv2.COLOR_BGR2RGB)


def save_gradcam_overlay(image_path: str | Path, heatmap: np.ndarray, output_path: str | Path) -> Path:
    """Overlay smooth Grad-CAM++ heatmap on original image and save to output path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with Image.open(image_path) as image:
            original = image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Invalid image for Grad-CAM overlay: {image_path}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to open image for Grad-CAM overlay: {image_path}") from exc

    original_arr = np.asarray(original, dtype=np.uint8)
    orig_h, orig_w = original_arr.shape[:2]

    # Chuẩn hóa heatmap về [0, 1], resize mượt bằng nội suy bậc 3 (INTER_CUBIC)
    heatmap_norm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    heatmap_resized = cv2.resize(
        heatmap_norm,
        (orig_w, orig_h),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)

    # Làm mịn nhẹ bằng GaussianBlur và chuẩn hóa lại đỉnh nhiệt
    kernel_size = max(5, (min(orig_w, orig_h) // 30) | 1)
    heatmap_blurred = cv2.GaussianBlur(heatmap_resized, (kernel_size, kernel_size), 0)
    max_val = float(np.max(heatmap_blurred))
    if max_val > 0.0:
        heatmap_blurred = heatmap_blurred / max_val

    heatmap_uint8 = np.uint8(np.clip(heatmap_blurred, 0.0, 1.0) * 255)
    heatmap_rgb = _apply_medical_colormap(heatmap_uint8)

    alpha = 0.4
    overlay = np.clip(
        (1.0 - alpha) * original_arr.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    Image.fromarray(overlay).save(output_path, format="JPEG", quality=95)
    return output_path


def generate_gradcam(
    image_path: str | Path,
    model: tf.keras.Model | None = None,
    age: float | int | str | None = None,
    sex: str | None = "unknown",
    localization: str | None = "unknown",
    preprocessor: Any = None,
    meta_vector: np.ndarray | None = None,
) -> str:
    """Generate Grad-CAM++ overlay for an image (and optional metadata) and return output filename."""
    inference_model = load_model_for_gradcam(model)
    img_array = preprocess_image_for_gradcam(image_path)

    effective_meta = meta_vector
    if is_multimodal_model(inference_model) and effective_meta is None:
        effective_meta = preprocess_metadata(
            age=age,
            sex=sex,
            localization=localization,
            preprocessor=preprocessor,
        )

    heatmap = make_gradcam_heatmap(
        img_array,
        inference_model,
        meta_vector=effective_meta,
    )

    original_stem = Path(image_path).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in original_stem)
    output_filename = f"gradcam_{safe_stem}_{uuid4().hex}.jpg"
    output_path = Path(config.OUTPUT_DIR) / output_filename

    save_gradcam_overlay(image_path=image_path, heatmap=heatmap, output_path=output_path)
    return output_filename
