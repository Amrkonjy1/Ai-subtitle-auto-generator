# Bundled FFmpeg (optional)

The app uses FFmpeg to extract audio and burn subtitles. If `ffmpeg` and
`ffprobe` are already on your `PATH` (for example from `brew install ffmpeg`
or `sudo apt install ffmpeg`), you can leave this folder empty.

On Windows, or to pin a specific version, put the binaries here:

- Windows: `ffmpeg.exe` and `ffprobe.exe` from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/)
- macOS / Linux: `ffmpeg` and `ffprobe` (must be executable)

A copy in this folder always takes priority over the system one. The
binaries are ignored by git.
