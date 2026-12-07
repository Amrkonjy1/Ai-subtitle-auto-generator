"""
Language helpers.

Whisper (and Groq's hosted Whisper) reports the detected language in
`verbose_json` as a lowercase English *name* ("english", "arabic"), but the
rest of the app, the Groq `language` request parameter and the Gemini prompt
all work with ISO-639-1 *codes* ("en", "ar"). Everything that crosses that
boundary must go through `normalize_language` so the two are never compared
directly.
"""

from __future__ import annotations

# ISO-639-1 code -> Whisper language name (lowercase), as used by Whisper's
# tokenizer. Covers every language Whisper can detect, not only the ones the
# UI offers as targets, so detection never falls through to "unknown".
WHISPER_LANGUAGES: dict[str, str] = {
    "en": "english", "zh": "chinese", "de": "german", "es": "spanish",
    "ru": "russian", "ko": "korean", "fr": "french", "ja": "japanese",
    "pt": "portuguese", "tr": "turkish", "pl": "polish", "ca": "catalan",
    "nl": "dutch", "ar": "arabic", "sv": "swedish", "it": "italian",
    "id": "indonesian", "hi": "hindi", "fi": "finnish", "vi": "vietnamese",
    "he": "hebrew", "uk": "ukrainian", "el": "greek", "ms": "malay",
    "cs": "czech", "ro": "romanian", "da": "danish", "hu": "hungarian",
    "ta": "tamil", "no": "norwegian", "th": "thai", "ur": "urdu",
    "hr": "croatian", "bg": "bulgarian", "lt": "lithuanian", "la": "latin",
    "mi": "maori", "ml": "malayalam", "cy": "welsh", "sk": "slovak",
    "te": "telugu", "fa": "persian", "lv": "latvian", "bn": "bengali",
    "sr": "serbian", "az": "azerbaijani", "sl": "slovenian", "kn": "kannada",
    "et": "estonian", "mk": "macedonian", "br": "breton", "eu": "basque",
    "is": "icelandic", "hy": "armenian", "ne": "nepali", "mn": "mongolian",
    "bs": "bosnian", "kk": "kazakh", "sq": "albanian", "sw": "swahili",
    "gl": "galician", "mr": "marathi", "pa": "punjabi", "si": "sinhala",
    "km": "khmer", "sn": "shona", "yo": "yoruba", "so": "somali",
    "af": "afrikaans", "oc": "occitan", "ka": "georgian", "be": "belarusian",
    "tg": "tajik", "sd": "sindhi", "gu": "gujarati", "am": "amharic",
    "yi": "yiddish", "lo": "lao", "uz": "uzbek", "fo": "faroese",
    "ht": "haitian creole", "ps": "pashto", "tk": "turkmen", "nn": "nynorsk",
    "mt": "maltese", "sa": "sanskrit", "lb": "luxembourgish", "my": "myanmar",
    "bo": "tibetan", "tl": "tagalog", "mg": "malagasy", "as": "assamese",
    "tt": "tatar", "haw": "hawaiian", "ln": "lingala", "ha": "hausa",
    "ba": "bashkir", "jw": "javanese", "su": "sundanese", "yue": "cantonese",
}

# Alternative names Whisper accepts or that other ASR providers return.
_ALIASES: dict[str, str] = {
    "burmese": "my", "valencian": "ca", "flemish": "nl", "haitian": "ht",
    "letzeburgesch": "lb", "pushto": "ps", "panjabi": "pa", "moldavian": "ro",
    "moldovan": "ro", "sinhalese": "si", "castilian": "es", "mandarin": "zh",
    "farsi": "fa", "filipino": "tl", "javanese": "jw",
}

_NAME_TO_CODE: dict[str, str] = {name: code for code, name in WHISPER_LANGUAGES.items()}
_NAME_TO_CODE.update(_ALIASES)


def normalize_language(value: str | None) -> str | None:
    """
    Turn whatever a provider reports as "language" into an ISO-639-1 code.

    Accepts codes ("en"), regional codes ("en-US", "pt_BR"), and names in any
    case ("English", "english"). Returns None when the value is empty or not
    recognised, so callers must handle "unknown" explicitly instead of
    comparing a garbage string against a code.
    """
    if not value:
        return None

    cleaned = value.strip().lower()
    if not cleaned or cleaned == "unknown":
        return None

    if cleaned in WHISPER_LANGUAGES:
        return cleaned

    # Regional variants: "en-us", "pt_br" -> "en", "pt"
    base = cleaned.replace("_", "-").split("-")[0]
    if base in WHISPER_LANGUAGES:
        return base

    return _NAME_TO_CODE.get(cleaned)


# --- Script detection --------------------------------------------------------
#
# Used to catch lines the model left untranslated: an Arabic subtitle with no
# Arabic letters in it is almost certainly still in the source language.
# Only languages with a distinctive script are listed; Latin-script targets
# (French, German...) cannot be checked this way and return None.

_SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "hebrew": [(0x0590, 0x05FF), (0xFB1D, 0xFB4F)],
    "cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F)],
    "greek": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "devanagari": [(0x0900, 0x097F)],
    "thai": [(0x0E00, 0x0E7F)],
    "hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)],
    "kana_or_han": [(0x3040, 0x30FF), (0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "armenian": [(0x0530, 0x058F)],
    "georgian": [(0x10A0, 0x10FF)],
    "tamil": [(0x0B80, 0x0BFF)],
    "kannada": [(0x0C80, 0x0CFF)],
    "bengali": [(0x0980, 0x09FF)],
}

LANGUAGE_SCRIPT: dict[str, str] = {
    "ar": "arabic", "fa": "arabic", "ur": "arabic", "ps": "arabic", "sd": "arabic",
    "he": "hebrew", "yi": "hebrew",
    "ru": "cyrillic", "uk": "cyrillic", "bg": "cyrillic", "be": "cyrillic",
    "mk": "cyrillic", "sr": "cyrillic", "kk": "cyrillic", "mn": "cyrillic", "tg": "cyrillic",
    "el": "greek",
    "hi": "devanagari", "mr": "devanagari", "ne": "devanagari", "sa": "devanagari",
    "th": "thai", "ko": "hangul", "ja": "kana_or_han", "zh": "han", "yue": "han",
    "hy": "armenian", "ka": "georgian", "ta": "tamil", "kn": "kannada", "bn": "bengali",
}


def script_matches(text: str, lang: str | None, min_share: float = 0.3) -> bool | None:
    """
    Does `text` look like it is written in `lang`'s script?

    Returns None when the language has no distinctive script (Latin-script
    languages) or the text has no letters at all (numbers, "♪"), because then
    the check cannot tell anything. Otherwise True when at least `min_share`
    of the letters are in the expected script; names and brand names in
    Latin letters are normal inside, say, Arabic subtitles, so the bar is low.
    """
    script = LANGUAGE_SCRIPT.get(lang or "")
    if not script:
        return None
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return None
    ranges = _SCRIPT_RANGES[script]
    in_script = sum(1 for ch in letters if any(lo <= ord(ch) <= hi for lo, hi in ranges))
    return in_script / len(letters) >= min_share


# --- Reading speed ------------------------------------------------------------
#
# Maximum characters per second a viewer can comfortably read. 17 cps is the
# common adult-content limit for alphabetic scripts; CJK characters carry far
# more information each, so their limits are much lower (Netflix timed-text
# style guides use roughly 4 for Japanese, 9 for Chinese, 12 for Korean).
_READING_SPEED_CPS: dict[str, float] = {"ja": 4.0, "zh": 9.0, "yue": 9.0, "ko": 12.0}
DEFAULT_READING_SPEED_CPS = 17.0

# Characters that fit in a two-line cue.
_MAX_CUE_CHARS: dict[str, int] = {"ja": 32, "zh": 32, "yue": 32, "ko": 32}
DEFAULT_MAX_CUE_CHARS = 84


def reading_speed_limit(lang: str | None) -> float:
    return _READING_SPEED_CPS.get(lang or "", DEFAULT_READING_SPEED_CPS)


def char_budget(duration_seconds: float, lang: str | None) -> int:
    """How many characters a cue of this length can hold in `lang`."""
    cap = _MAX_CUE_CHARS.get(lang or "", DEFAULT_MAX_CUE_CHARS)
    budget = int(max(duration_seconds, 0.0) * reading_speed_limit(lang))
    return max(min(budget, cap), min(8, cap))


def is_rtl(lang: str | None) -> bool:
    """True for languages written right to left (Arabic and Hebrew scripts)."""
    return LANGUAGE_SCRIPT.get(lang or "") in ("arabic", "hebrew")
