"""Training and evaluation script for skin cancer classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.dataset import get_datasets
from src.model import build_and_compile_model, unfreeze_model_for_finetuning


def get_callbacks(
    model_path=config.MODEL_PATH,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 2,
    min_lr: float = 1e-6,
    initial_value_threshold: float | None = None,
) -> list[tf.keras.callbacks.Callback]:
    """Create fresh training callbacks monitored by validation AUC."""
    checkpoint_kwargs: dict[str, Any] = {
        "filepath": str(model_path),
        "monitor": "val_auc",
        "mode": "max",
        "save_best_only": True,
        "verbose": 1,
    }
    if initial_value_threshold is not None:
        checkpoint_kwargs["initial_value_threshold"] = float(initial_value_threshold)

    return [
        tf.keras.callbacks.EarlyStopping( # dừng lại nếu sau N vòng mà điểm số vẫn thấp
            monitor="val_auc",
            mode="max",
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau( # nếu điểm số đứng im ở 2 vòng thì giảm tốc độ học
            monitor="val_auc",
            mode="max",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(**checkpoint_kwargs), # lưu lại mô hình có chất lượng tốt nhất
    ]


def train(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = config.EPOCHS,
    initial_epoch: int = 0,
    callbacks: list[tf.keras.callbacks.Callback] | None = None,
    class_weight: dict[int, float] | None = None,
) -> tf.keras.callbacks.History:
    """Train model and return history."""
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks or [],
        class_weight=class_weight,
        verbose=1,
    )
    return history


def merge_histories(
    history_stage1: tf.keras.callbacks.History | dict[str, list[float]],
    history_stage2: tf.keras.callbacks.History | dict[str, list[float]],
) -> dict[str, list[float]]:
    """Combine Stage 1 and Stage 2 training metric histories into a single dictionary."""
    h1 = history_stage1.history if hasattr(history_stage1, "history") else dict(history_stage1)
    h2 = history_stage2.history if hasattr(history_stage2, "history") else dict(history_stage2)

    merged: dict[str, list[float]] = {}
    for key in set(h1.keys()).union(h2.keys()):
        merged[key] = list(h1.get(key, [])) + list(h2.get(key, []))
    return merged


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset) -> dict[str, float]:
    """Evaluate model on test set and print metric summary."""
    results = model.evaluate(test_ds, verbose=1)
    metrics_dict = dict(zip(model.metrics_names, results))
    print("\nTest metrics:")
    for k, v in metrics_dict.items():
        print(f"- {k}: {v:.6f}")
    return metrics_dict


def _collect_true_labels(dataset: tf.data.Dataset) -> np.ndarray:
    """Collect ground-truth labels from a single- or multi-input tf.data dataset."""
    y_true_batches = []
    for batch in dataset:
        if isinstance(batch, tuple) and len(batch) >= 2:
            labels = batch[1]
        else:
            _, labels = batch
        y_true_batches.append(np.asarray(labels).reshape(-1))

    if not y_true_batches:
        return np.array([], dtype=np.int32)

    return np.concatenate(y_true_batches).astype(np.int32)


def _predict_probabilities(model: tf.keras.Model, dataset: tf.data.Dataset) -> np.ndarray:
    """Run model.predict safely on single- or multi-input tf.data datasets and return 1D float array."""
    preds = model.predict(dataset, verbose=1)
    return np.asarray(preds, dtype=np.float32).reshape(-1)


def predict_labels(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict probabilities and convert to binary labels."""
    y_true = _collect_true_labels(test_ds)
    if y_true.size == 0:
        return y_true, np.array([], dtype=np.float32), np.array([], dtype=np.int32)

    y_prob = _predict_probabilities(model, test_ds)
    y_pred = (y_prob >= threshold).astype(np.int32)
    return y_true, y_prob, y_pred


def find_optimal_thresholds(
    model: tf.keras.Model,
    val_ds: tf.data.Dataset,
    min_safety_recall: float = 0.95,
) -> dict[str, Any]:
    """
    Find optimal classification thresholds strictly on the validation set:
    1. Optimal threshold (tau*) maximizing Youden's J statistic (J = TPR - FPR).
    2. Medical safety fallback threshold: highest threshold achieving Recall >= min_safety_recall.
    """
    y_val = _collect_true_labels(val_ds)
    if y_val.size == 0 or np.unique(y_val).size < 2:
        print(
            "[WARNING] Validation set is empty or contains only one class. "
            "Falling back to default threshold 0.5."
        )
        return {
            "optimal_threshold": 0.5,
            "youden_j": 0.0,
            "safety_threshold_recall_95": 0.5,
            "val_tpr_at_optimal": 0.0,
            "val_fpr_at_optimal": 0.0,
            "val_tpr_at_safety": 0.0,
            "val_fpr_at_safety": 0.0,
            "min_safety_recall": float(min_safety_recall),
            "selection_metric": "fallback_default",
        }

    y_val_prob = _predict_probabilities(model, val_ds)
    fpr, tpr, thresholds = roc_curve(y_val, y_val_prob)

    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return {
            "optimal_threshold": 0.5,
            "youden_j": 0.0,
            "safety_threshold_recall_95": 0.5,
            "val_tpr_at_optimal": 0.0,
            "val_fpr_at_optimal": 0.0,
            "val_tpr_at_safety": 0.0,
            "val_fpr_at_safety": 0.0,
            "min_safety_recall": float(min_safety_recall),
            "selection_metric": "fallback_default",
        }

    # 1. Tối ưu Youden's J Statistic: J = TPR - FPR (chỉ xét các threshold hữu hạn)
    j_scores = tpr - fpr
    finite_indices = np.where(finite_mask)[0]
    best_rel_idx = int(np.argmax(j_scores[finite_indices]))
    best_idx = int(finite_indices[best_rel_idx])

    optimal_threshold = float(np.clip(thresholds[best_idx], 0.0, 1.0))
    best_j = float(j_scores[best_idx])

    # 2. Ngưỡng dự phòng an toàn y khoa: ngưỡng lớn nhất đảm bảo Recall (TPR) >= 0.95
    safety_mask = finite_mask & (tpr >= min_safety_recall)
    if np.any(safety_mask):
        safety_indices = np.where(safety_mask)[0]
        # thresholds từ roc_curve giảm dần -> chọn index đầu tiên (threshold lớn nhất)
        best_safety_idx = int(safety_indices[int(np.argmax(thresholds[safety_indices]))])
    else:
        # Nếu không đạt nổi min_safety_recall, chọn ngưỡng có TPR cao nhất
        best_safety_idx = int(finite_indices[int(np.argmax(tpr[finite_indices]))])

    safety_threshold = float(np.clip(thresholds[best_safety_idx], 0.0, 1.0))

    threshold_info = {
        "optimal_threshold": optimal_threshold,
        "youden_j": best_j,
        "safety_threshold_recall_95": safety_threshold,
        "val_tpr_at_optimal": float(tpr[best_idx]),
        "val_fpr_at_optimal": float(fpr[best_idx]),
        "val_tpr_at_safety": float(tpr[best_safety_idx]),
        "val_fpr_at_safety": float(fpr[best_safety_idx]),
        "min_safety_recall": float(min_safety_recall),
        "selection_metric": "youden_j",
    }

    print("\nValidation Threshold Optimization:")
    print(
        f"- Optimal threshold (tau*, Youden's J={best_j:.4f}): {optimal_threshold:.6f} "
        f"(Val TPR={tpr[best_idx]:.4f}, Val FPR={fpr[best_idx]:.4f})"
    )
    print(
        f"- Medical safety threshold (Recall >= {min_safety_recall:.2f}): {safety_threshold:.6f} "
        f"(Val TPR={tpr[best_safety_idx]:.4f}, Val FPR={fpr[best_safety_idx]:.4f})"
    )

    return threshold_info


def save_threshold_config(
    threshold_info: dict[str, Any],
    output_path: str | Path = config.THRESHOLD_CONFIG_PATH,
) -> Path:
    """Persist tuned threshold metadata to JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(threshold_info, fh, indent=2)
    print(f"Saved threshold configuration to: {path}")
    return path


def print_classification_outputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float | None = None,
) -> None:
    """Print threshold, confusion matrix, classification report, and F2-Score."""
    if y_true.size == 0:
        print("\nNo test samples available. Skipping confusion matrix and classification report.")
        return

    if threshold is not None:
        print(f"\nEvaluation Threshold (tau*): {threshold:.6f}")

    print("\nConfusion Matrix (labels: 0=benign, 1=malignant):")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print(cm)

    present_classes = np.unique(y_true)
    if present_classes.size < 2:
        only_class = int(present_classes[0])
        print(
            "\n[WARNING] Test set contains only one class "
            f"({only_class}). Classification report for both classes may be uninformative."
        )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["benign", "malignant"],
        zero_division=0,
    )
    print("\nClassification Report:")
    print(report)

    f2_score = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
    print(f"F2-Score (beta=2, malignant): {f2_score:.6f}")


def main() -> None:
    """Main training pipeline."""
    tf.random.set_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    print("Loading datasets...")
    train_ds, val_ds, test_ds, meta_dim, train_df = get_datasets(return_dfs=True)
    print(f"Metadata input dimension (meta_dim): {meta_dim}")

    # Tính toán class_weights cân bằng dựa trên nhãn thực tế của tập train
    classes = np.unique(train_df["target"].values)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["target"].values,
    )
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, weights)}
    print(f"\nCalculated class weights: {class_weights}")

    print("Building multi-modal model (Stage 1: frozen MobileNetV2 backbone)...")
    model, base_model = build_and_compile_model(
        input_shape=config.INPUT_SHAPE,
        meta_dim=meta_dim,
        learning_rate=config.WARMUP_LEARNING_RATE,
    )
    model.summary()

    # =========================================================================
    # STAGE 1: WARM-UP (Huấn luyện Classification Head, giữ backbone đóng băng)
    # =========================================================================
    print(
        f"\n[Stage 1/2] Warm-up training for {config.WARMUP_EPOCHS} epochs "
        f"(lr={config.WARMUP_LEARNING_RATE})..."
    )
    stage1_callbacks = get_callbacks(
        model_path=config.MODEL_PATH,
        early_stopping_patience=4,
        reduce_lr_patience=2,
        min_lr=1e-6,
    )
    history_stage1 = train(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=config.WARMUP_EPOCHS,
        initial_epoch=0,
        callbacks=stage1_callbacks,
        class_weight=class_weights,
    )

    # =========================================================================
    # STAGE 2: PARTIAL FINE-TUNING (Mở khóa các tầng cuối của MobileNetV2)
    # =========================================================================
    print(
        f"\n[Stage 2/2] Partial fine-tuning last {config.NUM_LAYERS_TO_UNFREEZE} layers "
        f"for {config.FINETUNE_EPOCHS} epochs (lr={config.FINETUNE_LEARNING_RATE})..."
    )
    model = unfreeze_model_for_finetuning(
        model=model,
        base_model=base_model,
        num_layers_to_unfreeze=config.NUM_LAYERS_TO_UNFREEZE,
        fine_tune_lr=config.FINETUNE_LEARNING_RATE,
    )

    # Khởi tạo lại (reset) toàn bộ callbacks để không bị ảnh hưởng bởi trạng thái Giai đoạn 1
    best_stage1_val_auc = max(history_stage1.history.get("val_auc", [0.0]))
    stage2_callbacks = get_callbacks(
        model_path=config.MODEL_PATH,
        early_stopping_patience=4,
        reduce_lr_patience=2,
        min_lr=1e-7,
        initial_value_threshold=best_stage1_val_auc,
    )

    initial_epoch = len(history_stage1.history["loss"])
    total_epochs = initial_epoch + config.FINETUNE_EPOCHS
    history_stage2 = train(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=total_epochs,
        initial_epoch=initial_epoch,
        callbacks=stage2_callbacks,
        class_weight=class_weights,
    )

    full_history = merge_histories(history_stage1, history_stage2)
    print(f"\nTwo-stage training completed. Total logged epochs: {len(full_history.get('loss', []))}")

    print("\nOptimizing decision threshold on validation set...")
    threshold_info = find_optimal_thresholds(model, val_ds, min_safety_recall=0.95)
    save_threshold_config(threshold_info, config.THRESHOLD_CONFIG_PATH)
    optimal_threshold = threshold_info["optimal_threshold"]

    print("\nEvaluating model on test set...")
    evaluate_model(model, test_ds)

    y_true, _, y_pred = predict_labels(model, test_ds, threshold=optimal_threshold)
    print_classification_outputs(y_true, y_pred, threshold=optimal_threshold)


if __name__ == "__main__":
    main()
