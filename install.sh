#!/usr/bin/env bash
# One-time setup on macOS and Linux: creates a private Python environment in
# .venv so the app's packages never conflict with system Python.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "Python 3.10 or newer is required." >&2
    exit 1
fi

[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env - open it and paste your GROQ_API_KEY and GEMINI_API_KEY."
fi

if ! command -v ffmpeg >/dev/null && [ ! -x ffmpeg_bin/ffmpeg ]; then
    case "$(uname)" in
        Darwin) echo "FFmpeg is not installed. Install it with: brew install ffmpeg" ;;
        *)      echo "FFmpeg is not installed. Install it with your package manager, e.g.: sudo apt install ffmpeg" ;;
    esac
fi

echo "Setup complete. Start the app with ./run.sh"
