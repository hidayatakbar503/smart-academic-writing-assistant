import re

from flask import current_app

from .hf_api import humanize_with_hf, humanize_with_hf_router
from ..utils.language import get_language_label
from ..utils.preprocessing import split_sentences


def humanize_text(text, language_selected, language_detected, ui_locale, tone="formal", detector_mode=None, source_name=None, extracted_text=None):
    language_used = language_selected if language_selected != "auto" else language_detected
    alt_tone = "casual" if tone == "formal" else "formal"
    primary_result = generate_humanized_variant(text, language_used, tone)
    alternate_result = generate_humanized_variant(text, language_used, alt_tone)
    api_used = primary_result["api_used"] or alternate_result["api_used"]
    combined_improvements = primary_result["improvements"] + alternate_result["improvements"]
    suggestions = dedupe_items(combined_improvements + humanizer_notes(language_used, ui_locale))

    return {
        "status": "success",
        "summary": summary_text(language_used, tone, ui_locale),
        "language_used": language_used,
        "language_detected": language_detected,
        "rewrites": [
            {"tone": tone, "text": primary_result["text"]},
            {"tone": alt_tone, "text": alternate_result["text"]},
        ],
        "suggestions": suggestions,
        "meta": {
            "language_label": get_language_label(language_used),
            "api_ready": api_available(),
            "api_used": api_used,
            "model": current_app.config.get("HF_CHAT_MODEL", "deepseek-ai/DeepSeek-V4-Pro:novita"),
            "api_errors": [item for item in [primary_result["error"], alternate_result["error"]] if item],
        },
    }


def generate_humanized_variant(text, language, tone):
    api_result = humanize_with_hf_router(
        text,
        language,
        tone,
        current_app.config.get("HF_CHAT_MODEL", "deepseek-ai/DeepSeek-V4-Pro:novita"),
    )
    if not api_result["success"]:
        api_result = humanize_with_hf(
            text,
            language,
            tone,
            current_app.config.get("HF_HUMANIZER_MODEL", "google/flan-t5-large"),
        )
    if api_result["success"] and api_result["rewrite"]:
        return {
            "text": api_result["rewrite"],
            "api_used": True,
            "improvements": api_result["improvements"],
            "error": None,
        }

    fallback_text = local_humanizer(text, language, tone)
    fallback_improvements = local_improvements(language, tone)
    if api_result["error"]:
        fallback_improvements = [api_fallback_note(api_result["error"])] + fallback_improvements
    return {
        "text": fallback_text,
        "api_used": False,
        "improvements": fallback_improvements,
        "error": api_result["error"],
    }


def api_available():
    return bool(
        (current_app.config.get("HF_API_ENABLED", False) and current_app.config.get("HF_API_KEY", ""))
        or bool(current_app.config.get("HF_TOKEN", ""))
    )


def local_humanizer(text, language, tone):
    sentences = split_sentences(text)
    if not sentences:
        return text
    output = []
    for index, sentence in enumerate(sentences):
        line = sentence.strip()
        if tone == "formal":
            line = formalize(line, language)
        else:
            line = relax(line, language, index)
        output.append(line)
    return " ".join(output)


def formalize(text, language):
    replacements = {
        "id": {
            r"\bbanget\b": "sangat",
            r"\bgak\b|\bnggak\b": "tidak",
            r"\baja\b": "saja",
            r"\bkayak\b": "seperti",
        },
        "en": {
            r"\bgonna\b": "going to",
            r"\bwanna\b": "want to",
            r"\bkinda\b": "somewhat",
            r"\bstuff\b": "materials",
        },
    }
    result = text
    for pattern, replacement in replacements[language].items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def relax(text, language, index):
    openers = {
        "id": ["Secara sederhana,", "Singkatnya,", "Dalam praktiknya,"],
        "en": ["In simple terms,", "Put briefly,", "In practice,"],
    }
    prefix = openers[language][index % len(openers[language])]
    text = text[0].lower() + text[1:] if text else text
    return f"{prefix} {text}"


def summary_text(language, tone, locale):
    if locale == "id":
        tone_text = "formal" if tone == "formal" else "santai"
        return f"Teks telah ditulis ulang dengan tone {tone_text}."
    tone_text = "formal" if tone == "formal" else "casual"
    return f"The text has been rewritten in a {tone_text} tone."


def humanizer_notes(language, locale):
    if locale == "id":
        notes = [
            "Mode lokal menggunakan aturan sederhana dan belum setara dengan model generatif penuh.",
            "Gunakan versi formal untuk konteks akademik dan versi santai untuk ide awal.",
        ]
        if language == "id":
            notes.append("Jika tersedia, API eksternal dapat meningkatkan kualitas parafrase Bahasa Indonesia.")
        return notes
    notes = [
        "Local mode uses lightweight rewriting rules and is not equivalent to a full generative model.",
        "Use the formal version for academic contexts and the casual version for drafting ideas.",
    ]
    if language == "id":
        notes.append("An external API can improve Indonesian paraphrasing quality when available.")
    return notes


def local_improvements(language, tone):
    base = [
        "Improved sentence flow with a lightweight local rewrite.",
        f"Prepared a {tone} tone version as a fallback.",
    ]
    if language == "id":
        base.append("Applied simple Indonesian wording normalization where possible.")
    return base


def api_fallback_note(error_code):
    mapping = {
        "http_401": "API unavailable, using local model because the API key is invalid.",
        "http_429": "API unavailable, using local model because the rate limit was reached.",
        "invalid_json": "API unavailable, using local model because the API response was invalid.",
        "request_failed": "API unavailable, using local model because the request failed.",
        "api_disabled": "API unavailable, using local model because API mode is disabled.",
    }
    return mapping.get(error_code, "API unavailable, using local model.")


def dedupe_items(items):
    seen = set()
    unique = []
    for item in items:
        normalized = item.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(normalized)
    return unique
