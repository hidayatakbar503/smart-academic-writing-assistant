def heuristic_ai_probability(raw_text, normalized_text, language):
    words = normalized_text.split()
    if not words:
        return 0.0

    unique_ratio = len(set(words)) / max(1, len(words))
    avg_length = sum(len(word) for word in words) / max(1, len(words))
    repetitive_bonus = max(0, 0.6 - unique_ratio) * 70
    polished_bonus = 12 if raw_text.count(",") > 2 else 0
    transition_bonus = 10 if any(phrase in raw_text.lower() for phrase in common_ai_phrases(language)) else 0
    length_bonus = min(18, avg_length * 1.7)
    probability = 25 + repetitive_bonus + polished_bonus + transition_bonus + length_bonus
    return round(max(5, min(95, probability)), 2)


def common_ai_phrases(language):
    if language == "id":
        return ["secara umum", "lebih lanjut", "pada dasarnya", "dapat disimpulkan"]
    return ["overall", "in conclusion", "moreover", "furthermore"]
