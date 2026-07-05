import re
from functools import lru_cache

try:
    from nltk.stem import PorterStemmer
    from nltk.tokenize import wordpunct_tokenize
except ImportError:  # pragma: no cover
    PorterStemmer = None
    wordpunct_tokenize = None

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
except ImportError:  # pragma: no cover
    StemmerFactory = None


STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "adalah", "itu",
    "ini", "karena", "dalam", "atau", "sebagai", "oleh", "bahwa", "akan", "juga",
}
STOPWORDS_EN = {
    "the", "and", "is", "in", "to", "of", "for", "with", "that", "this",
    "on", "as", "by", "an", "be", "are", "it", "or", "from", "at",
}
NORMALIZATION_ID = {"gk": "tidak", "ga": "tidak", "bgt": "banget", "krn": "karena", "tdk": "tidak"}


def preprocess_text(text, language):
    lowered = text.lower()
    normalized = normalize_id(lowered) if language == "id" else lowered
    cleaned = re.sub(r"[^\w\s]", " ", normalized)
    tokens = tokenize(cleaned)
    tokens = [token for token in tokens if token not in get_stopwords(language)]
    stemmed = stem_tokens(tokens, language)
    return {
        "cleaned_text": cleaned,
        "tokens": stemmed,
        "normalized_text": " ".join(stemmed),
    }


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence for sentence in sentences if sentence.strip()]


def tokenize(text):
    if wordpunct_tokenize is not None:
        return [token for token in wordpunct_tokenize(text) if token.strip()]
    return re.findall(r"\b\w+\b", text)


def get_stopwords(language):
    return STOPWORDS_ID if language == "id" else STOPWORDS_EN


def normalize_id(text):
    words = text.split()
    return " ".join(NORMALIZATION_ID.get(word, word) for word in words)


@lru_cache(maxsize=1)
def get_indonesian_stemmer():
    if StemmerFactory is None:
        return None
    factory = StemmerFactory()
    return factory.create_stemmer()


@lru_cache(maxsize=1)
def get_english_stemmer():
    return PorterStemmer() if PorterStemmer is not None else None


def stem_tokens(tokens, language):
    if language == "id":
        stemmer = get_indonesian_stemmer()
        if stemmer is not None:
            return [stemmer.stem(token) for token in tokens]
        return tokens

    stemmer = get_english_stemmer()
    if stemmer is not None:
        return [stemmer.stem(token) for token in tokens]
    return tokens
