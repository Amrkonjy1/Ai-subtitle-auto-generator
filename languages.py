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
