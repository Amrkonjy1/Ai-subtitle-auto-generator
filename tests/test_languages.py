import pytest

from auto_subtitler.languages import normalize_language


@pytest.mark.parametrize("raw, expected", [
    ("english", "en"),          # what Whisper verbose_json actually returns
    ("English", "en"),
    ("arabic", "ar"),
    ("en", "en"),               # already a code
    ("EN", "en"),
    ("en-US", "en"),            # regional variants
    ("pt_BR", "pt"),
    ("castilian", "es"),        # Whisper alias
    ("haitian creole", "ht"),   # multi-word name
    ("yue", "yue"),             # 3-letter code Whisper uses
])
def test_normalize_language_maps_names_and_codes(raw, expected):
    assert normalize_language(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "unknown", "klingon"])
def test_normalize_language_returns_none_when_unrecognised(raw):
    assert normalize_language(raw) is None
