from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import Flask, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from src import config
from src.gradcam import generate_gradcam
from src.image_validator import validate_skin_image
from src.predict import (
    is_multimodal_model,
    load_meta_preprocessor,
    load_trained_model,
    predict_image,
)

app = Flask(__name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
CACHED_MODEL = None
MODEL_LOAD_ERROR = None
CACHED_PREPROCESSOR = None
PREPROCESSOR_LOAD_ERROR = None

VALID_SEX_OPTIONS = {"unknown", "male", "female"}
VALID_LOCALIZATION_OPTIONS = {
    "unknown",
    "back",
    "face",
    "lower extremity",
    "upper extremity",
    "trunk",
    "chest",
    "abdomen",
    "neck",
    "scalp",
    "ear",
    "hand",
    "foot",
    "acral",
    "genital",
}


def evaluate_clinical_risk(avg_prob: float, std: float) -> dict[str, Any]:
    """
    Đánh giá kết quả lâm sàng theo 3 kịch bản:
    1. 0.35 <= avg_prob <= 0.65 HOẶC std > 0.15:
       -> 'Vùng Không Chắc Chắn (Uncertain) - Yêu cầu bác sĩ chuyên khoa đánh giá lâm sàng'
    2. avg_prob > 0.65:
       -> 'Nguy cơ Ác tính (Malignant)'
    3. avg_prob < 0.35:
       -> 'Nhiều khả năng Lành tính (Benign)'
    """
    if (0.35 <= avg_prob <= 0.65) or (std > 0.15):
        reason = (
            f"Độ bất định góc nhìn cao (std = {std * 100:.1f}% > 15%)."
            if std > 0.15
            else f"Xác suất ác tính nằm trong vùng ranh giới nghi ngờ ({avg_prob * 100:.1f}%)."
        )
        return {
            "status": "uncertain",
            "title": "Vùng Không Chắc Chắn (Uncertain)",
            "description": "Yêu cầu bác sĩ chuyên khoa đánh giá lâm sàng.",
            "badge_class": "badge-uncertain",
            "reason": reason,
        }
    elif avg_prob > 0.65:
        return {
            "status": "malignant",
            "title": "Nguy cơ Ác tính (Malignant)",
            "description": "Mô hình nhận thấy các dấu hiệu nghi ngờ khối u ác tính.",
            "badge_class": "badge-malignant",
            "reason": f"Xác suất ác tính cao ({avg_prob * 100:.1f}%) và dự đoán đồng nhất qua các góc nhìn.",
        }
    else:
        return {
            "status": "benign",
            "title": "Nhiều khả năng Lành tính (Benign)",
            "description": "Các đặc trưng hình thái nghiêng về tổn thương lành tính.",
            "badge_class": "badge-benign",
            "reason": f"Xác suất ác tính thấp ({avg_prob * 100:.1f}%) và dự đoán đồng nhất qua các góc nhìn.",
        }


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_cached_model():
    global CACHED_MODEL, MODEL_LOAD_ERROR

    if CACHED_MODEL is not None:
        return CACHED_MODEL

    if MODEL_LOAD_ERROR is not None:
        raise MODEL_LOAD_ERROR

    try:
        CACHED_MODEL = load_trained_model()
        return CACHED_MODEL
    except Exception as exc:
        MODEL_LOAD_ERROR = exc
        raise


def get_cached_preprocessor():
    global CACHED_PREPROCESSOR, PREPROCESSOR_LOAD_ERROR

    if CACHED_PREPROCESSOR is not None:
        return CACHED_PREPROCESSOR

    if PREPROCESSOR_LOAD_ERROR is not None:
        raise PREPROCESSOR_LOAD_ERROR

    try:
        CACHED_PREPROCESSOR = load_meta_preprocessor()
        return CACHED_PREPROCESSOR
    except Exception as exc:
        PREPROCESSOR_LOAD_ERROR = exc
        raise


def parse_clinical_metadata(form_data) -> tuple[float | None, str, str]:
    """Parse optional age, sex, and localization inputs from Flask request.form."""
    age_raw = (form_data.get("age") or "").strip()
    age: float | None = None
    if age_raw:
        try:
            age = float(age_raw)
        except ValueError as exc:
            raise ValueError("Độ tuổi không hợp lệ. Vui lòng nhập một số từ 0 đến 120.") from exc
        if age < 0 or age > 120:
            raise ValueError("Độ tuổi phải nằm trong khoảng từ 0 đến 120.")

    sex = (form_data.get("sex") or "unknown").strip().lower()
    if sex not in VALID_SEX_OPTIONS:
        sex = "unknown"

    localization = (form_data.get("localization") or "unknown").strip().lower()
    if localization not in VALID_LOCALIZATION_OPTIONS:
        localization = "unknown"

    return age, sex, localization


def save_uploaded_file(file_storage) -> tuple[Path, str]:
    original_name = secure_filename(file_storage.filename or "")
    if not original_name:
        raise ValueError("Tên file không hợp lệ.")

    unique_name = f"{uuid4().hex}_{original_name}"
    save_path = Path(config.UPLOAD_DIR) / unique_name
    file_storage.save(save_path)
    return save_path, unique_name


@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "result": None,
        "error": None,
        "uploaded_image_url": None,
        "uploaded_filename": None,
        "gradcam_url": None,
        "gradcam_warning": None,
        "form_data": {
            "age": request.form.get("age", "") if request.method == "POST" else "",
            "sex": request.form.get("sex", "unknown") if request.method == "POST" else "unknown",
            "localization": (
                request.form.get("localization", "unknown")
                if request.method == "POST"
                else "unknown"
            ),
        },
    }

    if request.method == "POST":
        uploaded = request.files.get("image")

        if uploaded is None:
            context["error"] = "Vui lòng chọn một ảnh để tải lên."
            return render_template("index.html", **context)

        if uploaded.filename == "":
            context["error"] = "Tên file trống. Vui lòng chọn file ảnh hợp lệ."
            return render_template("index.html", **context)

        if not allowed_file(uploaded.filename):
            context["error"] = "Định dạng không hỗ trợ. Chỉ chấp nhận JPG, JPEG hoặc PNG."
            return render_template("index.html", **context)

        try:
            age, sex, localization = parse_clinical_metadata(request.form)
        except ValueError as meta_exc:
            context["error"] = str(meta_exc)
            return render_template("index.html", **context)

        try:
            saved_path, unique_name = save_uploaded_file(uploaded)

            # Tiền kiểm tra sắc độ da hợp lệ trước khi chạy AI
            validation = validate_skin_image(saved_path)
            if not validation["is_valid"]:
                saved_path.unlink(missing_ok=True)
                context["error"] = (
                    f"{validation['reason']} "
                    f"(Tỷ lệ vùng da: {validation['skin_ratio'] * 100:.1f}%)"
                )
                return render_template("index.html", **context)

            model = get_cached_model()
            preprocessor = get_cached_preprocessor() if is_multimodal_model(model) else None

            prediction = predict_image(
                saved_path,
                model=model,
                age=age,
                sex=sex,
                localization=localization,
                preprocessor=preprocessor,
            )

            # Đánh giá lâm sàng theo 3 kịch bản ngưỡng TTA
            avg_prob = prediction["malignant_probability"]
            std = prediction["uncertainty"]
            prediction["clinical_eval"] = evaluate_clinical_risk(avg_prob, std)

            context["result"] = prediction
            context["uploaded_filename"] = uploaded.filename
            context["uploaded_image_url"] = url_for("uploaded_file", filename=unique_name)

            try:
                gradcam_filename = generate_gradcam(
                    saved_path,
                    model=model,
                    age=age,
                    sex=sex,
                    localization=localization,
                    preprocessor=preprocessor,
                )
                context["gradcam_url"] = url_for("output_file", filename=gradcam_filename)
            except Exception as gradcam_exc:
                app.logger.warning("Grad-CAM generation failed: %s", gradcam_exc)
                context["gradcam_warning"] = (
                    "Không thể tạo ảnh Grad-CAM cho ảnh này. "
                    "Kết quả dự đoán chính vẫn hợp lệ."
                )

        except FileNotFoundError as fnf_exc:
            if "meta_preprocessor" in str(fnf_exc):
                context["error"] = (
                    "Chưa tìm thấy bộ tiền xử lý metadata (meta_preprocessor.joblib). "
                    "Vui lòng chạy lệnh: python -m src.train"
                )
            else:
                context["error"] = (
                    "Chưa tìm thấy model đã train. Vui lòng chạy lệnh: python -m src.train"
                )
        except ValueError:
            context["error"] = (
                "Không thể xử lý ảnh đã tải lên. Vui lòng dùng ảnh JPG/PNG rõ ràng và thử lại."
            )
        except RuntimeError:
            context["error"] = "Hệ thống dự đoán gặp sự cố. Vui lòng thử lại sau."
        except Exception:
            context["error"] = "Đã xảy ra lỗi không mong muốn. Vui lòng thử lại."

    return render_template("index.html", **context)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    safe_name = secure_filename(filename)
    if not safe_name or safe_name != filename:
        return ("Not found", 404)
    return send_from_directory(config.UPLOAD_DIR, safe_name)


@app.route("/outputs/<path:filename>")
def output_file(filename: str):
    safe_name = secure_filename(filename)
    if not safe_name or safe_name != filename:
        return ("Not found", 404)
    return send_from_directory(config.OUTPUT_DIR, safe_name)


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
