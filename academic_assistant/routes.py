from flask import Blueprint, render_template, request

from .localization import get_locale_translations
from .services.detector import detect_ai_text
from .services.file_processor import extract_text_from_upload
from .services.humanizer import humanize_text
from .utils.language import detect_language, resolve_language


main = Blueprint("main", __name__)


FEATURE_META = {
    "detect-ai": {"service": detect_ai_text},
    "humanizer": {"service": humanize_text},
}


def build_context(locale, page_key, extra=None):
    context = {
        "t": get_locale_translations(locale),
        "ui_locale": locale,
        "page_key": page_key,
        "feature_cards": [
            {"endpoint": "main.detector", "key": "detector"},
            {"endpoint": "main.humanizer_page", "key": "humanizer"},
        ],
    }
    if extra:
        context.update(extra)
    return context


def get_ui_locale():
    locale = request.values.get("ui_locale", "id")
    return locale if locale in {"id", "en"} else "id"


def default_form_data():
    return {
        "text": "",
        "language_selected": "id",
        "tone": "formal",
        "detector_mode": "hybrid",
    }


def process_feature(feature_name, template_key):
    ui_locale = get_ui_locale()
    t = get_locale_translations(ui_locale)
    result = None
    form_data = default_form_data()

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        selected = request.form.get("language_selected", "id")
        tone = request.form.get("tone", "formal")
        detector_mode = request.form.get("detector_mode", "hybrid")
        detected = detect_language(text)
        language_used = resolve_language(selected, detected)
        form_data = {
            "text": text,
            "language_selected": selected,
            "tone": tone,
            "detector_mode": detector_mode,
        }

        if text:
            result = FEATURE_META[feature_name]["service"](
                text=text,
                language_selected=selected,
                language_detected=detected,
                ui_locale=ui_locale,
                tone=tone,
                detector_mode=detector_mode,
            )
        else:
            result = {
                "status": "error",
                "summary": t["empty_state"],
                "language_used": language_used,
                "language_detected": detected,
                "suggestions": [],
                "warnings": [],
            }

    return render_template(
        "tool.html",
        **build_context(
            ui_locale,
            template_key,
            {
                "result": result,
                "form_data": form_data,
                "feature_name": feature_name,
            },
        ),
    )


@main.route("/")
def home():
    ui_locale = get_ui_locale()
    return render_template("home.html", **build_context(ui_locale, "home"))


@main.route("/detect-ai", methods=["GET", "POST"])
def detector():
    return process_feature("detect-ai", "detector")


@main.route("/detect-file", methods=["POST"])
def detect_file():
    ui_locale = get_ui_locale()
    selected = request.form.get("language_selected", "id")
    detector_mode = request.form.get("detector_mode", "hybrid")
    upload = request.files.get("file")
    extracted = extract_text_from_upload(upload)
    form_data = default_form_data()
    form_data["language_selected"] = selected
    form_data["detector_mode"] = detector_mode

    if not extracted["success"]:
        result = {
            "status": "error",
            "summary": file_error_message(extracted["error"], ui_locale),
            "language_used": selected,
            "language_detected": selected if selected != "auto" else "id",
            "suggestions": [],
            "warnings": build_file_warnings(extracted, ui_locale),
            "source_name": extracted.get("filename", ""),
        }
        return render_template(
            "tool.html",
            **build_context(
                ui_locale,
                "detector",
                {"result": result, "form_data": form_data, "feature_name": "detect-ai"},
            ),
        )

    text = extracted["text"]
    detected = detect_language(text)
    result = detect_ai_text(
        text=text,
        language_selected=selected,
        language_detected=detected,
        ui_locale=ui_locale,
        detector_mode=detector_mode,
        source_name=extracted["filename"],
        extracted_text=text,
    )
    if extracted["ocr_used"]:
        result.setdefault("warnings", []).append(ocr_notice(ui_locale))

    return render_template(
        "tool.html",
        **build_context(
            ui_locale,
            "detector",
            {"result": result, "form_data": form_data, "feature_name": "detect-ai"},
        ),
    )


@main.route("/humanizer", methods=["GET", "POST"])
def humanizer_page():
    return process_feature("humanizer", "humanizer")


def file_error_message(error_code, locale):
    messages = {
        "id": {
            "empty_file": "File kosong atau tidak ditemukan.",
            "unsupported_format": "Format file tidak didukung. Gunakan PDF atau DOCX.",
            "pdf_library_missing": "Library PDF belum tersedia.",
            "docx_library_missing": "Library DOCX belum tersedia.",
            "docx_extract_failed": "Gagal mengekstrak teks dari file DOCX.",
            "ocr_unavailable": "Teks PDF tidak terbaca dan OCR belum tersedia.",
            "tesseract_missing": "Engine Tesseract OCR belum terpasang atau belum masuk PATH sistem.",
            "pdf_render_failed": "Halaman PDF gagal diubah menjadi gambar untuk proses OCR.",
            "ocr_failed": "OCR gagal membaca isi PDF.",
            "ocr_no_text": "OCR berjalan, tetapi tidak menemukan teks yang terbaca pada gambar PDF.",
            "no_text_found": "Tidak ada teks yang dapat diekstrak dari file.",
        },
        "en": {
            "empty_file": "The file is empty or missing.",
            "unsupported_format": "Unsupported file format. Please use PDF or DOCX.",
            "pdf_library_missing": "The PDF library is not available.",
            "docx_library_missing": "The DOCX library is not available.",
            "docx_extract_failed": "Failed to extract text from the DOCX file.",
            "ocr_unavailable": "PDF text extraction failed and OCR is not available.",
            "tesseract_missing": "The Tesseract OCR engine is not installed or not available in the system PATH.",
            "pdf_render_failed": "The PDF pages could not be rendered as images for OCR processing.",
            "ocr_failed": "OCR failed to read the PDF content.",
            "ocr_no_text": "OCR ran successfully, but no readable text was found in the PDF images.",
            "no_text_found": "No text could be extracted from the file.",
        },
    }
    return messages.get(locale, messages["en"]).get(error_code, error_code)


def ocr_notice(locale):
    if locale == "id":
        return "Teks diekstrak menggunakan OCR karena ekstraksi PDF biasa tidak berhasil."
    return "The text was extracted using OCR because standard PDF extraction did not succeed."


def build_file_warnings(extracted, locale):
    warnings = []
    detail = (extracted.get("detail") or "").strip()
    if not detail:
        return warnings
    if locale == "id":
        warnings.append(f"Detail teknis: {detail}")
    else:
        warnings.append(f"Technical detail: {detail}")
    return warnings
