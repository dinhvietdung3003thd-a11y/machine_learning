"""Utilities for loading and preparing HAM10000 datasets with TensorFlow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

CLINICAL_NUM_FEATURES = ["age"]
CLINICAL_CAT_FEATURES = ["sex", "localization"]
CLINICAL_FEATURES = CLINICAL_NUM_FEATURES + CLINICAL_CAT_FEATURES


# Priority order required by project prompt.
_IMAGE_SEARCH_DIRS = [
    Path(config.BASE_DIR) / "HAM10000_images_part_1",
    Path(config.BASE_DIR) / "HAM10000_images_part_2",
    Path(config.BASE_DIR) / "dataset" / "images_sample",
]


# Metadata path preference: use config first, then fallback to real repo structure.
_METADATA_CANDIDATES = [
    Path(config.METADATA_PATH),
    Path(config.BASE_DIR) / "dataset" / "metadata" / "HAM10000_metadata.csv",
]


def load_metadata() -> pd.DataFrame:
    """Load metadata CSV and validate required columns."""
    metadata_path = next((p for p in _METADATA_CANDIDATES if p.exists()), None)
    if metadata_path is None:
        candidates = " | ".join(str(p) for p in _METADATA_CANDIDATES)
        raise FileNotFoundError(
            f"Metadata file not found. Expected one of: {candidates}"
        )

    df = pd.read_csv(metadata_path)

    required_columns = {"image_id", "dx", *CLINICAL_FEATURES}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    # Giữ lại thêm các cột lâm sàng (age, sex, localization) và chuẩn hóa kiểu dữ liệu cơ bản
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    print(f"Loaded metadata: {metadata_path}")
    print(f"Metadata rows: {len(df)}")
    return df


def create_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target column (mel=1, others=0)."""
    data = df.copy()
    data["target"] = (data["dx"] == "mel").astype("int32")
    return data


def resolve_image_path(image_id: str) -> Optional[str]:
    """Resolve image path for an image_id with directory fallback order."""
    filename = f"{image_id}.jpg"

    for directory in _IMAGE_SEARCH_DIRS:
        candidate = directory / filename
        if candidate.exists():
            return str(candidate)

    return None


def add_image_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Add image_path column resolved from image_id."""
    data = df.copy()
    data["image_path"] = data["image_id"].map(resolve_image_path)
    return data


def filter_existing_images(df: pd.DataFrame) -> pd.DataFrame:
    # kiểm tra nếu không có ảnh nào được tìm thấy, thì sẽ báo lỗi để người dùng kiểm tra lại đường dẫn dataset
    """Keep only rows with existing images and print summary stats."""
    total_rows = len(df)
    filtered = df[df["image_path"].notna()].copy()
    found_rows = len(filtered)
    missing_rows = total_rows - found_rows

    print(f"Metadata rows total: {total_rows}")
    print(f"Images found: {found_rows}")
    print(f"Images missing: {missing_rows}")

    if found_rows == 0:
        raise ValueError("No images found from metadata. Check dataset folder paths.")

    if found_rows < 50:
        print(
            "[WARNING] Fewer than 50 images were found. "
            "This is suitable for pipeline testing only, not real training."
        )

    return filtered


def _can_stratify(df: pd.DataFrame) -> bool:
    """Return True if stratified splitting is safe for a two-step split."""
    if "target" not in df.columns:
        return False

    value_counts = df["target"].value_counts()
    if len(value_counts) < 2:
        return False

    # conservative threshold to avoid split failures on small datasets
    return bool((value_counts >= 3).all())


def split_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    """Split dataframe into train/val/test with 70/15/15 ratio."""
    if len(df) < 3:
        raise ValueError("Need at least 3 samples to create train/val/test splits.")

    stratify_main = df["target"] if _can_stratify(df) else None
    if stratify_main is None:
        print("[WARNING] Stratify disabled for first split due to small/imbalanced classes.")

    train_df, temp_df = train_test_split(
        df,
        test_size=1.0 - config.TRAIN_RATIO,
        random_state=config.RANDOM_SEED,
        stratify=stratify_main,
    )

    temp_can_stratify = _can_stratify(temp_df)
    stratify_temp = temp_df["target"] if temp_can_stratify else None
    if stratify_temp is None:
        print("[WARNING] Stratify disabled for second split due to small/imbalanced classes.")

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=config.RANDOM_SEED,
        stratify=stratify_temp,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_metadata_preprocessor() -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer for age, sex, and localization."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("age", numeric_pipeline, CLINICAL_NUM_FEATURES),
            ("cat", categorical_pipeline, CLINICAL_CAT_FEATURES),
        ]
    )


def fit_and_transform_metadata(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: str | Path | None = config.META_PREPROCESSOR_PATH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, ColumnTransformer]:
    """
    Fit ColumnTransformer strictly on train_df (preventing Data Leakage),
    then transform val_df and test_df and optionally persist with joblib.
    """
    preprocessor = build_metadata_preprocessor()

    train_meta = preprocessor.fit_transform(train_df[CLINICAL_FEATURES]).astype(np.float32)
    val_meta = preprocessor.transform(val_df[CLINICAL_FEATURES]).astype(np.float32)
    test_meta = preprocessor.transform(test_df[CLINICAL_FEATURES]).astype(np.float32)

    meta_dim = int(train_meta.shape[1])

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, out_path)
        print(f"Saved metadata preprocessor to: {out_path} (meta_dim={meta_dim})")

    return train_meta, val_meta, test_meta, meta_dim, preprocessor


def preprocess_image(image_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read, decode, resize, and normalize an image for model input."""
    image_bytes = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, config.IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def augment_image(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Apply random data augmentation to a single training image:
    - Random horizontal and vertical flips (skin lesions have no fixed orientation)
    - Random 90-degree rotations (0, 90, 180, 270 degrees)
    - Subtle brightness and contrast variations
    """
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)

    rotations = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=rotations)

    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def _preprocess_multimodal(
    image_path: tf.Tensor,
    meta_vector: tf.Tensor,
    label: tf.Tensor,
) -> Tuple[dict[str, tf.Tensor], tf.Tensor]:
    """Decode/normalize image and pair with encoded clinical metadata dictionary."""
    image, label = preprocess_image(image_path, label)
    meta_vector = tf.cast(meta_vector, tf.float32)
    return {"image_input": image, "meta_input": meta_vector}, label


def _augment_multimodal(
    inputs: dict[str, tf.Tensor],
    label: tf.Tensor,
) -> Tuple[dict[str, tf.Tensor], tf.Tensor]:
    """Apply image augmentation only to the image_input branch."""
    augmented_image, label = augment_image(inputs["image_input"], label)
    return {"image_input": augmented_image, "meta_input": inputs["meta_input"]}, label


def build_tf_dataset(
    df: pd.DataFrame,
    meta_vectors: np.ndarray,
    shuffle: bool = False,
    augment: bool = False,
) -> tf.data.Dataset:
    """
    Build multi-modal tf.data.Dataset yielding:
    ({'image_input': image, 'meta_input': meta_vector}, label).
    """
    paths = df["image_path"].astype(str).tolist()
    meta_arr = np.asarray(meta_vectors, dtype=np.float32)
    labels = df["target"].astype("int32").tolist()

    dataset = tf.data.Dataset.from_tensor_slices((paths, meta_arr, labels))

    if shuffle:
        buffer_size = max(len(df), config.BATCH_SIZE * 4)
        dataset = dataset.shuffle(buffer_size=buffer_size, seed=config.RANDOM_SEED)

    # 1. Đọc và tiền xử lý ảnh + đóng gói dictionary 2 đầu vào
    dataset = dataset.map(_preprocess_multimodal, num_parallel_calls=tf.data.AUTOTUNE)

    # 2. CHỈ tăng cường dữ liệu (Data Augmentation) cho nhánh image_input ở tập Train
    if augment:
        dataset = dataset.map(_augment_multimodal, num_parallel_calls=tf.data.AUTOTUNE)

    # 3. Đóng batch và prefetch song song để tối ưu tốc độ
    dataset = dataset.batch(config.BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def get_datasets(
    return_dfs: bool = False,
    save_preprocessor: bool = True,
) -> Tuple[Any, ...]:
    """Run full multi-modal data pipeline and return (train_ds, val_ds, test_ds, meta_dim[, train_df])."""
    df = load_metadata()
    df = create_binary_target(df)
    df = add_image_paths(df)
    df = filter_existing_images(df)

    train_df, val_df, test_df = split_dataframe(df)

    print(f"Split sizes => train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print("Target distribution (train):")
    print(train_df["target"].value_counts().sort_index())
    print("Target distribution (val):")
    print(val_df["target"].value_counts().sort_index())
    print("Target distribution (test):")
    print(test_df["target"].value_counts().sort_index())

    # Fit ColumnTransformer CHỈ trên train_df để tránh Data Leakage
    save_path = config.META_PREPROCESSOR_PATH if save_preprocessor else None
    train_meta, val_meta, test_meta, meta_dim, _ = fit_and_transform_metadata(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        save_path=save_path,
    )

    # Chỉ bật augment=True cho train_ds, val_ds và test_ds giữ nguyên ảnh gốc
    train_ds = build_tf_dataset(train_df, train_meta, shuffle=True, augment=True)
    val_ds = build_tf_dataset(val_df, val_meta, shuffle=False, augment=False)
    test_ds = build_tf_dataset(test_df, test_meta, shuffle=False, augment=False)

    if return_dfs:
        return train_ds, val_ds, test_ds, meta_dim, train_df

    return train_ds, val_ds, test_ds, meta_dim


if __name__ == "__main__":
    print("Running multi-modal dataset pipeline check...")
    train_ds, val_ds, test_ds, meta_dim = get_datasets()
    print("TensorFlow multi-modal datasets built successfully.")
    print(f"Metadata feature dimension (meta_dim): {meta_dim}")
    print(f"Train dataset object: {train_ds}")
    print(f"Validation dataset object: {val_ds}")
    print(f"Test dataset object: {test_ds}")
