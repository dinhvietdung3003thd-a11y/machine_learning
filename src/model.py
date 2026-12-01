"""Model building utilities for skin cancer binary classification."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, metrics

from src import config


def build_model(
    input_shape=config.INPUT_SHAPE,
    base_trainable: bool = False,
    dropout_rate_1: float = 0.3,
    dropout_rate_2: float = 0.2,
    dense_units: int = 128,
) -> tf.keras.Model:
    """Build MobileNetV2-based binary classification model."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = base_trainable

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x) # nén toàn bộ thông tin bức ảnh thành một chuỗi ngắn gọn
    x = layers.Dropout(dropout_rate_1)(x) # tính năng "chống học vẹt" bằng cách ngẫu nhiên tắt một số đơn vị trong quá trình huấn luyện
    x = layers.Dense(dense_units, activation="relu")(x) # Lớp tư duy sâu, nơi AI chắp nối các dữ kiện lại với nhau.
    x = layers.Dropout(dropout_rate_2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x) # Lớp đầu ra, sử dụng hàm sigmoid để đưa ra xác suất dự đoán cho lớp dương tính (có ung thư da).

    model = models.Model(inputs=inputs, outputs=outputs, name="skin_cancer_mobilenetv2")
    return model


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


def build_and_compile_model(
    input_shape=config.INPUT_SHAPE,
    learning_rate: float = config.LEARNING_RATE,
    gamma: float = 2.0,
    alpha: float = 0.8,
) -> tf.keras.Model:
    """Convenience helper to build and compile the default model."""
    model = build_model(input_shape=input_shape)
    return compile_model(
        model,
        learning_rate=learning_rate,
        gamma=gamma,
        alpha=alpha,
    )
