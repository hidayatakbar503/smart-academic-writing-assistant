import re


INDONESIAN_MARKERS = {"yang", "dan", "dengan", "untuk", "dalam", "adalah", "pada", "tidak", "sebagai"}
ENGLISH_MARKERS = {"the", "and", "with", "for", "that", "this", "are", "is", "in"}


def detect_language(text):
    lowered = text.lower()
    id_hits = sum(1 for word in INDONESIAN_MARKERS if re.search(rf"\b{word}\b", lowered))
    en_hits = sum(1 for word in ENGLISH_MARKERS if re.search(rf"\b{word}\b", lowered))
    return "id" if id_hits >= en_hits else "en"


def resolve_language(selected, detected):
    return detected if selected == "auto" else selected


def get_language_label(language):
    return "Bahasa Indonesia" if language == "id" else "English"
