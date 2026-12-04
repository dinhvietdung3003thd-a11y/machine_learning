"""Model building utilities for skin cancer binary classification."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, metrics

from src import config


BASE_MODEL_NAME = "mobilenetv2_backbone"


def build_model(
    input_shape=config.INPUT_SHAPE,
    meta_dim: int = 19,
    base_trainable: bool = False,
    dropout_rate_1: float = 0.3,
    dropout_rate_2: float = 0.2,
    dense_units: int = 128,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build Multi-input (CNN + MLP) binary classification model and return (model, base_model):
    - image_input -> MobileNetV2 -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(128, relu)
    - meta_input  -> Dense(32, relu) -> BatchNormalization -> Dropout(0.2) -> Dense(16, relu)
    - Fusion      -> Concatenate -> Dense(64, relu) -> Dropout(0.2) -> Dense(1, sigmoid)
    """
    if meta_dim <= 0:
        raise ValueError(f"meta_dim must be a positive integer, got {meta_dim}.")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        name=BASE_MODEL_NAME,
    )
    base_model.trainable = base_trainable

    # 1. Đầu vào khớp với dictionary từ tf.data.Dataset
    image_input = layers.Input(shape=input_shape, name="image_input")
    meta_input = layers.Input(shape=(meta_dim,), name="meta_input")

    # 2. Nhánh Ảnh (CNN - MobileNetV2)
    img_x = base_model(image_input, training=False)
    img_x = layers.GlobalAveragePooling2D(name="img_gap")(img_x)
    img_x = layers.Dropout(dropout_rate_1, name="img_dropout")(img_x)
    img_branch = layers.Dense(dense_units, activation="relu", name="img_dense")(img_x)

    # 3. Nhánh Metadata lâm sàng (MLP nhẹ cho CPU)
    meta_x = layers.Dense(32, activation="relu", name="meta_dense_1")(meta_input)
    meta_x = layers.BatchNormalization(name="meta_bn")(meta_x)
    meta_x = layers.Dropout(dropout_rate_2, name="meta_dropout")(meta_x)
    meta_branch = layers.Dense(16, activation="relu", name="meta_dense_2")(meta_x)

    # 4. Hợp nhất (Fusion) 2 nhánh
    fused = layers.Concatenate(name="fusion_concat")([img_branch, meta_branch])
    fused = layers.Dense(64, activation="relu", name="fusion_dense")(fused)
    fused = layers.Dropout(0.2, name="fusion_dropout")(fused)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(fused)

    model = models.Model(
        inputs={"image_input": image_input, "meta_input": meta_input},
        outputs=outputs,
        name="skin_cancer_multimodal_mobilenetv2",
    )
    return model, base_model


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = config.LEARNING_RATE,
    gamma: float = 2.0,
    alpha: float = 0.8,
) -> tf.keras.Model:
    """Compile model with BinaryFocalCrossentropy to handle severe class imbalance."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryFocalCrossentropy(
            gamma=gamma,  # gamma=2.0: Giảm trọng số của các ca dễ đoán (easy examples), dồn sự chú ý của gradient vào các ca bệnh khó/ranh giới
            alpha=alpha,  # alpha=0.8: Gán trọng số cao (0.8) cho lớp 1 (Ác tính/Melanoma) so với lớp 0 (0.2), bù đắp tỉ lệ mất cân bằng dữ liệu
        ),
        metrics=[
            metrics.BinaryAccuracy(name="accuracy"),
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
            metrics.AUC(name="auc"),
        ],
    )
    return model


def unfreeze_model_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    num_layers_to_unfreeze: int = config.NUM_LAYERS_TO_UNFREEZE,
    fine_tune_lr: float = config.FINETUNE_LEARNING_RATE,
    gamma: float = 2.0,
    alpha: float = 0.8,
) -> tf.keras.Model:
    """
    Unfreeze the last `num_layers_to_unfreeze` layers of `base_model` for Stage 2
    partial fine-tuning while keeping all BatchNormalization layers frozen.
    """
    if num_layers_to_unfreeze < 0:
        raise ValueError("num_layers_to_unfreeze must be non-negative.")

    base_model.trainable = True
    total_layers = len(base_model.layers)
    freeze_until = max(0, total_layers - num_layers_to_unfreeze)

    for idx, layer in enumerate(base_model.layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            # Giữ cố định BatchNormalization để bảo toàn thống kê mean/variance của ImageNet
            layer.trainable = False
        elif idx < freeze_until:
            layer.trainable = False
        else:
            layer.trainable = True

    return compile_model(
        model,
        learning_rate=fine_tune_lr,
        gamma=gamma,
        alpha=alpha,
    )


def build_and_compile_model(
    input_shape=config.INPUT_SHAPE,
    meta_dim: int = 19,
    learning_rate: float = config.LEARNING_RATE,
    gamma: float = 2.0,
    alpha: float = 0.8,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Convenience helper to build and compile the multi-modal model, returning (model, base_model)."""
    model, base_model = build_model(input_shape=input_shape, meta_dim=meta_dim)
    compiled_model = compile_model(
        model,
        learning_rate=learning_rate,
        gamma=gamma,
        alpha=alpha,
    )
    return compiled_model, base_model
