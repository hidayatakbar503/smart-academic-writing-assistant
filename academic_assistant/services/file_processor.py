import os
from io import BytesIO
from tempfile import NamedTemporaryFile

from flask import current_app

try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None

try:
    from docx import Document
except ImportError:  # pragma: no cover
    Document = None

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def extract_text_from_upload(upload):
    if upload is None or not upload.filename:
        return error_result("empty_file", "", ocr_used=False)

    extension = os.path.splitext(upload.filename)[1].lower()
    if extension not in SUPPORTED_EXTENSIONS:
        return error_result("unsupported_format", upload.filename, ocr_used=False)

    file_bytes = upload.read()
    if not file_bytes:
        return error_result("empty_file", upload.filename, ocr_used=False)

    if extension == ".docx":
        return extract_docx_text(file_bytes, upload.filename)
    return extract_pdf_text(file_bytes, upload.filename)


def extract_docx_text(file_bytes, filename):
    if Document is None:
        return error_result("docx_library_missing", filename, ocr_used=False)

    try:
        document = Document(BytesIO(file_bytes))
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        text = "\n".join(paragraphs).strip()
        return finalize_text(text, filename, ocr_used=False)
    except Exception as exc:
        return error_result("docx_extract_failed", filename, ocr_used=False, detail=str(exc))


def extract_pdf_text(file_bytes, filename):
    if pdfplumber is None:
        return error_result("pdf_library_missing", filename, ocr_used=False)

    try:
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
        text = "\n".join(page for page in pages if page).strip()
        if text:
            return finalize_text(text, filename, ocr_used=False)
    except Exception as exc:
        return extract_pdf_text_with_ocr(file_bytes, filename, pdf_detail=str(exc))

    return extract_pdf_text_with_ocr(file_bytes, filename)


def extract_pdf_text_with_ocr(file_bytes, filename, pdf_detail=""):
    if pdfplumber is None or pytesseract is None:
        return error_result("ocr_unavailable", filename, ocr_used=False)
    if not is_tesseract_available():
        return error_result(
            "tesseract_missing",
            filename,
            ocr_used=False,
            detail="Tesseract OCR engine is not installed or not available in PATH.",
        )

    temp_path = None
    render_failures = 0
    ocr_failures = 0
    last_ocr_error = ""
    try:
        with NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        text_parts = []
        with pdfplumber.open(temp_path) as pdf:
            for page in pdf.pages[:5]:
                try:
                    image = page.to_image(resolution=150).original
                except Exception as exc:
                    render_failures += 1
                    last_ocr_error = str(exc)
                    continue
                try:
                    text_parts.append(pytesseract.image_to_string(image))
                except Exception as exc:
                    ocr_failures += 1
                    last_ocr_error = str(exc)
                    continue
        text = "\n".join(part.strip() for part in text_parts if part.strip()).strip()
        if text:
            return finalize_text(text, filename, ocr_used=True)
        if render_failures and not text_parts:
            return error_result("pdf_render_failed", filename, ocr_used=True, detail=last_ocr_error or pdf_detail)
        if ocr_failures:
            return error_result("ocr_failed", filename, ocr_used=True, detail=last_ocr_error)
        return error_result("ocr_no_text", filename, ocr_used=True, detail=pdf_detail)
    except Exception as exc:
        return error_result("ocr_failed", filename, ocr_used=True, detail=str(exc))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def finalize_text(text, filename, ocr_used):
    cleaned = text.strip()
    if not cleaned:
        return error_result("no_text_found", filename, ocr_used=ocr_used)

    max_length = current_app.config.get("MAX_EXTRACTED_TEXT_LENGTH", 20000)
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]

    return {"success": True, "text": cleaned, "error": None, "filename": filename, "ocr_used": ocr_used, "detail": ""}


def is_tesseract_available():
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def error_result(error_code, filename, ocr_used, detail=""):
    return {
        "success": False,
        "text": "",
        "error": error_code,
        "filename": filename,
        "ocr_used": ocr_used,
        "detail": detail,
    }
