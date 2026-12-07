"""
Configuration module for Auto Subtitler.
Manages API keys, supported languages, and default settings.
"""

import os
import platform
import shutil
from dotenv import load_dotenv

# The repository root (one level above this package): .env, output/, logs/,
# ffmpeg_bin/ and fonts/ all live there.
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load .env from the app folder. Real environment variables win, so a key set
# in the shell or by a launcher is never silently replaced by a stale file.
load_dotenv(os.path.join(APP_DIR, ".env"), override=False)

# --- API Keys ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- Web UI ---
# 127.0.0.1 keeps the app private to this computer. Binding to 0.0.0.0 would
# let anyone on the same Wi-Fi use your API keys and see your videos.
SERVER_HOST = os.getenv("AUTO_SUBTITLER_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("AUTO_SUBTITLER_PORT", "7860"))

# --- FFmpeg Path ---
# A bundled copy in ffmpeg_bin/ wins over the system one, on every OS.
FFMPEG_DIR = os.path.join(APP_DIR, "ffmpeg_bin")


def find_executable(name: str, bundled_dir: str = FFMPEG_DIR) -> str | None:
    """Locate ffmpeg/ffprobe: ffmpeg_bin/ first (with or without .exe), then PATH."""
    for candidate in (name + ".exe", name):
        path = os.path.join(bundled_dir, candidate)
        if os.path.isfile(path) and (os.name == "nt" or os.access(path, os.X_OK)):
            return path
    return shutil.which(name)


# Fall back to the bare name so the error message at call time stays clear.
FFMPEG_PATH = find_executable("ffmpeg") or "ffmpeg"
FFPROBE_PATH = find_executable("ffprobe") or "ffprobe"

# --- Whisper Settings ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")  # or whisper-large-v3-turbo
MAX_AUDIO_CHUNK_SIZE_MB = 24  # Stay under Groq's 25MB limit
CHUNK_DURATION_MINUTES = 10  # ~10 min chunks for safety

# --- Translation Settings ---
# Gemini 2.5 models are only served to projects that already used them, so a
# new user with a fresh key needs a current model. Override in .env.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Tried in order when GEMINI_MODEL is overloaded (503), out of quota (429) or
# not served to this key (404). Comma separated; empty disables fallback.
GEMINI_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite").split(",") if m.strip()
]
# A second Gemini pass that checks every translated line against the source
# and fixes grammar, spelling and mistranslations (see proofreader.py).
PROOFREAD = os.getenv("PROOFREAD", "1").strip().lower() not in ("0", "false", "no", "off")
PROOFREAD_BATCH_SIZE = 40
TRANSLATION_BATCH_SIZE = 30  # Segments per API call
TRANSLATION_CONTEXT_WINDOW = 3  # Previous/next segments for context
GEMINI_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", GEMINI_MODEL)  # quality/judge.py only
TRANSLATION_MAX_ATTEMPTS = 4
# "lines": one translation per Whisper segment (default, proven).
# "sentences": translate whole sentences, then split them back over the cues
# (experimental, see sentence_mode.py). Measure on your golden set first.
TRANSLATION_MODE = os.getenv("TRANSLATION_MODE", "lines").strip().lower()
if TRANSLATION_MODE not in ("lines", "sentences"):
    TRANSLATION_MODE = "lines"  # Per batch; only failed lines are re-sent

# --- Subtitle Styling (ASS format for FFmpeg) ---
# FontName is chosen per target language and OS (see video_processor.font_for);
# set SUBTITLE_FONT in .env to force one font for everything.
SUBTITLE_FONT_OVERRIDE = os.getenv("SUBTITLE_FONT", "")
# Drop .ttf/.otf files here (e.g. Noto Sans Arabic) and FFmpeg will use them.
FONTS_DIR = os.path.join(APP_DIR, "fonts")
SUBTITLE_STYLE = {
    "FontName": "Arial",
    "FontSize": "18",
    "PrimaryColour": "&H00FFFFFF",  # White (BBGGRR)
    "OutlineColour": "&H00000000",  # Black
    "Outline": "2",
    "Shadow": "1",
    "Alignment": "2",  # Bottom center
    "MarginV": "25",
}

# --- Supported Languages ---
# Map of language code -> display name
SUPPORTED_LANGUAGES = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "hy": "Armenian",
    "az": "Azerbaijani",
    "be": "Belarusian",
    "bs": "Bosnian",
    "bg": "Bulgarian",
    "ca": "Catalan",
    "zh": "Chinese",
    "hr": "Croatian",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "gl": "Galician",
    "de": "German",
    "el": "Greek",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "is": "Icelandic",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "kk": "Kazakh",
    "ko": "Korean",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "mk": "Macedonian",
    "ms": "Malay",
    "mr": "Marathi",
    "mi": "Maori",
    "ne": "Nepali",
    "no": "Norwegian",
    "fa": "Persian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sr": "Serbian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "es": "Spanish",
    "sw": "Swahili",
    "sv": "Swedish",
    "tl": "Tagalog",
    "ta": "Tamil",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "cy": "Welsh",
}

# Reverse lookup: display name -> code
LANGUAGE_NAME_TO_CODE = {v: k for k, v in SUPPORTED_LANGUAGES.items()}

# Output, scratch, cache and log directories
OUTPUT_DIR = os.path.join(APP_DIR, "output")
TEMP_DIR = os.path.join(APP_DIR, "temp")
# Finished API results, so re-running a video after a failure does not pay
# again for the parts that already succeeded. Safe to delete at any time.
CACHE_DIR = os.path.join(APP_DIR, ".cache")
CACHE_ENABLED = os.getenv("AUTO_SUBTITLER_CACHE", "1") not in ("0", "false", "no")
LOG_DIR = os.path.join(APP_DIR, "logs")

# Create directories
for _directory in (OUTPUT_DIR, TEMP_DIR, CACHE_DIR, LOG_DIR):
    os.makedirs(_directory, exist_ok=True)


def check_environment() -> list[str]:
    """Problems that would stop a run, in plain words, for the UI and the log."""
    problems = []
    if not GROQ_API_KEY:
        problems.append("GROQ_API_KEY is missing. Add it to the .env file next to app.py.")
    if not GEMINI_API_KEY:
        problems.append("GEMINI_API_KEY is missing. Add it to the .env file next to app.py.")
    if not find_executable("ffmpeg") or not find_executable("ffprobe"):
        hint = {
            "Windows": "Download an FFmpeg build and put ffmpeg.exe and ffprobe.exe in the ffmpeg_bin folder.",
            "Darwin": "Install it with: brew install ffmpeg",
        }.get(platform.system(), "Install it with your package manager, e.g.: sudo apt install ffmpeg")
        problems.append(f"FFmpeg was not found. {hint}")
    return problems
