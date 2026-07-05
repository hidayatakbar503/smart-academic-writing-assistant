import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from flask import current_app

from .hf_api import detect_with_hf
from ..utils.language import get_language_label
from ..utils.preprocessing import preprocess_text, split_sentences
from ..utils.vectorizer import heuristic_ai_probability

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
except ImportError:  # pragma: no cover
    TfidfVectorizer = None
    LogisticRegression = None


def detect_ai_text(text, language_selected, language_detected, ui_locale, tone=None, detector_mode="local", source_name=None, extracted_text=None):
    language_used = language_selected if language_selected != "auto" else language_detected
    processed = preprocess_text(text, language_used)
    sentences = split_sentences(text)
    local_probability = classifier_probability(text, processed["normalized_text"], language_used)
    api_result = detect_with_hf(
        text,
        current_app.config.get("HF_DETECTOR_MODEL", "facebook/bart-large-mnli"),
    ) if detector_mode in {"api", "hybrid"} else {
        "available": False,
        "success": False,
        "probability": None,
        "reasoning": "",
        "error": None,
    }
    probability, api_probability_display, mode_used, warnings = combine_probabilities(local_probability, api_result, detector_mode, ui_locale)
    label = label_probability(probability, ui_locale)
    highlights = build_sentence_highlights(sentences, processed["tokens"], language_used)
    sentence_map = build_sentence_map(sentences, language_used)

    return {
        "status": "success",
        "summary": label,
        "language_used": language_used,
        "language_detected": language_detected,
        "probability": probability,
        "local_probability": round(local_probability, 2),
        "api_probability": api_probability_display,
        "combined_probability": probability,
        "detector_mode": detector_mode,
        "mode_used": mode_used,
        "label": label,
        "highlights": highlights,
        "sentence_map": sentence_map,
        "suggestions": detector_suggestions(probability, ui_locale),
        "warnings": warnings,
        "extracted_text_preview": extracted_text[:1200] if extracted_text else None,
        "source_name": source_name,
        "meta": {
            "language_label": get_language_label(language_used),
            "api_reasoning": api_result.get("reasoning", ""),
            "api_error": api_result.get("error"),
            "api_used": api_result.get("success", False),
            "model": current_app.config.get("HF_DETECTOR_MODEL", "facebook/bart-large-mnli"),
        },
    }


@lru_cache(maxsize=2)
def load_language_training_data(language):
    data_path = Path(__file__).resolve().parents[2] / "data" / "ai_detector_samples.json"
    with open(data_path, "r", encoding="utf-8") as file:
        rows = json.load(file)
    samples = [row for row in rows if row["language"] == language]
    return samples


@lru_cache(maxsize=2)
def train_language_model(language):
    if TfidfVectorizer is None or LogisticRegression is None:
        return None, None

    samples = load_language_training_data(language)
    if not samples:
        return None, None

    documents = []
    labels = []
    for sample in samples:
        processed = preprocess_text(sample["text"], language)
        documents.append(processed["normalized_text"])
        labels.append(sample["label"])

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    features = vectorizer.fit_transform(documents)
    model = LogisticRegression(max_iter=1000)
    model.fit(features, labels)
    return vectorizer, model


def classifier_probability(raw_text, normalized_text, language):
    vectorizer, model = train_language_model(language)
    base_probability = heuristic_ai_probability(raw_text, normalized_text, language)
    if vectorizer is None or model is None:
        return base_probability

    ml_probability = model.predict_proba(vectorizer.transform([normalized_text]))[0][1] * 100
    combined = (ml_probability * 0.65) + (base_probability * 0.35)
    return round(max(5, min(95, combined)), 2)


def combine_probabilities(local_probability, api_result, detector_mode, locale):
    warnings = []
    if detector_mode == "local":
        return round(local_probability, 2), round(local_probability, 2), "local", warnings

    if detector_mode == "api":
        if api_result["success"] and api_result["probability"] is not None:
            return round(api_result["probability"], 2), round(api_result["probability"], 2), "api", warnings
        warnings.append(api_warning(locale, api_result.get("error")))
        return round(local_probability, 2), round(local_probability, 2), "local-fallback", warnings

    if api_result["success"] and api_result["probability"] is not None:
        combined = (local_probability * 0.55) + (api_result["probability"] * 0.45)
        return round(combined, 2), round(api_result["probability"], 2), "hybrid", warnings

    warnings.append(api_warning(locale, api_result.get("error")))
    return round(local_probability, 2), round(local_probability, 2), "local-fallback", warnings


def api_warning(locale, error_code=None):
    detail = {
        "http_401": {
            "id": "API unavailable, using local model. Kunci API tidak valid.",
            "en": "API unavailable, using local model. The API key is invalid.",
        },
        "http_429": {
            "id": "API unavailable, using local model. Batas permintaan API tercapai.",
            "en": "API unavailable, using local model. The API rate limit was reached.",
        },
        "invalid_json": {
            "id": "API unavailable, using local model. Respons API tidak valid.",
            "en": "API unavailable, using local model. The API returned invalid JSON.",
        },
    }
    if error_code in detail:
        return detail[error_code][locale]
    if locale == "id":
        return "API unavailable, using local model."
    return "API unavailable, using local model."


def build_sentence_highlights(sentences, tokens, language):
    token_counts = Counter(tokens)
    results = []
    for sentence in sentences:
        lowered = sentence.lower()
        score = 0.0
        repeated_terms = sum(1 for token, count in token_counts.items() if count > 3 and token in lowered)
        length = len(sentence.split())
        if repeated_terms:
            score += min(0.35, repeated_terms * 0.08)
        if 12 <= length <= 18:
            score += 0.15
        if any(phrase in lowered for phrase in generic_phrases(language)):
            score += 0.25
        if len(set(lowered.split())) / max(1, len(lowered.split())) < 0.65:
            score += 0.2
        if score >= 0.25:
            results.append({"sentence": sentence.strip(), "score": round(min(score, 0.95) * 100, 2)})
    return results


def build_sentence_map(sentences, language):
    mapped = []
    for sentence in sentences:
        cleaned = sentence.strip()
        if not cleaned:
            continue
        probability = sentence_probability(cleaned, language)
        mapped.append(
            {
                "text": cleaned,
                "probability": probability,
                "label": sentence_label(probability),
                "css_class": sentence_css_class(probability),
            }
        )
    return mapped


def sentence_probability(sentence, language):
    processed = preprocess_text(sentence, language)
    return classifier_probability(sentence, processed["normalized_text"], language)


def sentence_label(probability):
    if probability >= 70:
        return "AI"
    if probability >= 45:
        return "Mixed"
    return "Human"


def sentence_css_class(probability):
    if probability >= 70:
        return "ai"
    if probability >= 45:
        return "mixed"
    return "human"


def generic_phrases(language):
    if language == "id":
        return ["pada dasarnya", "secara umum", "lebih lanjut", "dengan demikian", "dapat disimpulkan"]
    return ["in conclusion", "overall", "moreover", "in addition", "it is important to note"]


def label_probability(probability, locale):
    if locale == "id":
        if probability >= 70:
            return "Cenderung ditulis AI"
        if probability >= 45:
            return "Teks campuran atau tidak pasti"
        return "Cenderung ditulis manusia"
    if probability >= 70:
        return "Likely AI-written"
    if probability >= 45:
        return "Mixed or uncertain"
    return "Likely human-written"


def detector_suggestions(probability, locale):
    if locale == "id":
        if probability >= 70:
            return [
                "Tambahkan detail pengalaman atau sudut pandang pribadi.",
                "Variasikan panjang kalimat dan gunakan contoh yang lebih spesifik.",
            ]
        return [
            "Pertahankan variasi kosakata dan struktur kalimat.",
            "Tambahkan bukti atau referensi bila ingin membuat argumen lebih akademik.",
        ]
    if probability >= 70:
        return [
            "Add more personal perspective or context-specific evidence.",
            "Vary sentence length and include more concrete examples.",
        ]
    return [
        "Keep the vocabulary and sentence structure varied.",
        "Add evidence or references to strengthen the academic tone.",
    ]
