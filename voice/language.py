"""Lightweight language hints for matching local speech voices."""

import re
import unicodedata

_SCRIPT_LANGUAGES = {
    "ARABIC": "ar",
    "BENGALI": "bn",
    "DEVANAGARI": "hi",
    "GURMUKHI": "pa",
    "GUJARATI": "gu",
    "HANGUL": "ko",
    "HIRAGANA": "ja",
    "KATAKANA": "ja",
    "KANNADA": "kn",
    "MALAYALAM": "ml",
    "ORIYA": "or",
    "TAMIL": "ta",
    "TELUGU": "te",
    "THAI": "th",
    "CJK": "zh",
    "IDEOGRAPH": "zh",
    "CYRILLIC": "ru",
    "GREEK": "el",
    "HEBREW": "he",
}

_LATIN_HINTS = (
    ("pt", ("não", "você", "obrigado", "ção", "ões")),
    ("es", ("ñ", "¿", "¡", "gracias", "está", "los", "las")),
    ("fr", ("ç", "œ", "bonjour", "merci", "vous", "les", "une")),
    ("de", ("ß", "ä", "ö", "ü")),
    ("it", ("ciao", "grazie", "che", "gli", "una", "perché")),
)


def detect_language(text: str) -> str | None:
    """Return a best-effort ISO language code, or None when ambiguous."""
    for character in text:
        name = unicodedata.name(character, "")
        for marker, language in _SCRIPT_LANGUAGES.items():
            if marker in name:
                return language

    lowered = text.casefold()
    for language, hints in _LATIN_HINTS:
        if any(hint in lowered for hint in hints):
            return language
    if re.search(r"\b(?:danke|und|nicht)\b", lowered):
        return "de"
    if re.search(r"\b(the|and|is|are|you|what|how|hello|thanks)\b", lowered):
        return "en"
    return None


def language_name(language: str) -> str:
    """Return a readable name for a short language code."""
    names = {
        "ar": "Arabic",
        "bn": "Bengali",
        "de": "German",
        "el": "Greek",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "gu": "Gujarati",
        "he": "Hebrew",
        "hi": "Hindi",
        "it": "Italian",
        "ja": "Japanese",
        "kn": "Kannada",
        "ko": "Korean",
        "ml": "Malayalam",
        "or": "Odia",
        "pa": "Punjabi",
        "pt": "Portuguese",
        "ru": "Russian",
        "ta": "Tamil",
        "te": "Telugu",
        "th": "Thai",
        "zh": "Chinese",
    }
    return names.get(language, language)
