"""
Auto Subtitler — Gradio Web Interface.
Two-phase workflow:
  Phase 1: Upload video → Transcribe → Translate → Review SRT
  Phase 2: Edit SRT → Burn subtitles → Download final video + SRT
"""

import logging
import logging.handlers
import os

import gradio as gr

from auto_subtitler.config import (
    TRANSLATION_MODE, LOG_DIR, OUTPUT_DIR, SERVER_HOST, SERVER_PORT, SUPPORTED_LANGUAGES, check_environment,
)
from auto_subtitler.pipeline import REVIEW_HEADERS, run_transcription_pipeline, run_burn_pipeline
from auto_subtitler.translator import TranslationError
from auto_subtitler.video_processor import SubtitleLayout

logger = logging.getLogger("auto_subtitler")


def setup_logging() -> str:
    """
    Log to the console and to logs/app.log (rotated at 5 MB, 3 files kept).

    When something goes wrong on a user's machine, that file is what they
    attach to a bug report: it has every API retry, rejected batch and
    FFmpeg error, which the UI only summarises. API keys are never logged.
    """
    log_path = os.path.join(LOG_DIR, "app.log")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [file_handler, console]
    # Third-party HTTP clients log every request at INFO; keep the file useful.
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_path


AUTO_DETECT = "Auto-detect"


def get_language_choices():
    """Get formatted language choices for dropdown."""
    return sorted([f"{name} ({code})" for code, name in SUPPORTED_LANGUAGES.items()])


def get_source_language_choices():
    """Source dropdown: auto-detect first, then every language."""
    return [AUTO_DETECT] + get_language_choices()


def parse_language_choice(choice: str) -> str:
    """Extract language code from dropdown choice like 'English (en)'."""
    if not choice or choice == AUTO_DETECT:
        return ""
    # Extract code from parentheses
    if "(" in choice and ")" in choice:
        return choice.split("(")[-1].rstrip(")")
    return choice


def phase1_transcribe(video_file, source_language, target_language, vocabulary, sentence_mode, progress=gr.Progress(track_tqdm=False)):
    """
    Phase 1: Transcribe video and translate subtitles.
    Returns SRT content for review.
    """
    if video_file is None:
        raise gr.Error("Please upload a video file first!")
    
    video_path = video_file
    
    target_code = parse_language_choice(target_language)
    if not target_code:
        raise gr.Error("Please select a target language!")
    
    problems = check_environment()
    if problems:
        raise gr.Error(" ".join(problems))
    
    def progress_callback(message, fraction):
        progress(fraction, desc=message)
    
    try:
        result = run_transcription_pipeline(
            video_path=video_path,
            target_lang=target_code,
            source_lang=parse_language_choice(source_language) or None,
            progress_callback=progress_callback,
            vocabulary=vocabulary or "",
            translation_mode="sentences" if sentence_mode else "lines",
        )
        
        detected_name = SUPPORTED_LANGUAGES.get(result.detected_lang, result.detected_lang)
        status_msg = f"Detected: **{detected_name}** → Target: **{SUPPORTED_LANGUAGES.get(target_code, target_code)}**"
        status_msg += f"  \nVideo: {result.layout.describe()}"
        flagged = sum(1 for seg in result.segments if seg.flags)
        if result.untranslated:
            status_msg += f"  \n**{result.untranslated} line(s) could not be translated** and are still in the original language."
        if flagged:
            status_msg += f"  \n{flagged} line(s) have warnings: check the Warnings column below."
        
        return (
            result.srt_content,   # SRT text area
            status_msg,           # Status message
            result.srt_path,      # Hidden SRT path
            gr.update(interactive=True, variant="primary"),  # Enable burn button
            result.review_rows(), # Side-by-side review table
            result.source_srt_path,  # Original-language SRT download
            {"output_dir": result.output_dir, "language": result.target_lang, "layout": result.layout.to_dict()},  # for phase 2
        )
        
    except TranslationError as e:
        # Transcription worked; say so, and give the reason in words a user can act on.
        logger.exception("Translation failed for %s", video_path)
        raise gr.Error(f"{e} (details in logs/app.log)", title="Translation failed", duration=None)
    except Exception as e:
        logger.exception("Phase 1 failed for %s", video_path)
        raise gr.Error(f"{e} (details in logs/app.log)", title="Transcription failed", duration=None)


def phase2_burn(video_file, srt_content, run_info, progress=gr.Progress(track_tqdm=False)):
    """
    Phase 2: Burn the (edited) SRT into the video.
    """
    if video_file is None:
        raise gr.Error("No video file found! Please upload a video first.")
    
    if not srt_content or not srt_content.strip():
        raise gr.Error("SRT content is empty! Please generate subtitles first.")
    
    video_path = video_file
    run_info = run_info or {}
    
    def progress_callback(message, fraction):
        progress(fraction, desc=message)
    
    try:
        output_video, output_srt = run_burn_pipeline(
            video_path=video_path,
            srt_content=srt_content,
            progress_callback=progress_callback,
            output_dir=run_info.get("output_dir"),
            language=run_info.get("language"),
            layout=SubtitleLayout.from_dict(run_info.get("layout")),
        )
        
        return (
            output_video,   # Output video
            output_srt,     # Output SRT file download
            "Subtitled video is ready! Download below."  # Status
        )
        
    except ValueError as e:  # invalid SRT after editing
        raise gr.Error(str(e), title="Fix the subtitles first", duration=None)
    except Exception as e:
        logger.exception("Phase 2 failed for %s", video_path)
        raise gr.Error(f"{e} (details in logs/app.log)", title="Burning subtitles failed", duration=None)


# --- Custom CSS ---
custom_css = """
/* Dark premium theme overrides */
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

/* Title styling */
.title-text {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.5em !important;
    font-weight: 800 !important;
    margin-bottom: 0 !important;
}

.subtitle-text {
    text-align: center;
    color: #888 !important;
    font-size: 1.1em !important;
    margin-top: 0 !important;
}

/* Phase cards */
.phase-card {
    border: 1px solid rgba(102, 126, 234, 0.3) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    background: rgba(102, 126, 234, 0.03) !important;
}

/* Button enhancements */
.primary-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    font-size: 1.1em !important;
    padding: 12px 32px !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
}

.burn-btn {
    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%) !important;
    border: none !important;
    font-size: 1.1em !important;
    padding: 12px 32px !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(245, 87, 108, 0.4) !important;
}

.burn-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(245, 87, 108, 0.6) !important;
}

/* Status badge */
.status-box {
    padding: 12px 20px !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
}

/* SRT editor */
.srt-editor textarea {
    font-family: 'Consolas', 'Monaco', 'Courier New', monospace !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}

/* Footer */
.footer-text {
    text-align: center;
    color: #666 !important;
    font-size: 0.85em !important;
    margin-top: 20px !important;
}
"""


# Gradio 6 takes theme and css in launch(), not in the Blocks constructor.
THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="purple",
    neutral_hue="slate",
    font=["system-ui", "sans-serif"],  # no Google Fonts download: works offline
)


def create_ui():
    """Create and configure the Gradio interface."""
    
    with gr.Blocks(title="Auto Subtitler — AI-Powered Video Subtitles") as app:
        
        # --- Header ---
        gr.HTML("""
            <div style="text-align: center; padding: 20px 0 10px 0;">
                <h1 class="title-text">Auto Subtitler</h1>
                <p class="subtitle-text">AI-powered video transcription & translation • Groq Whisper + Gemini</p>
            </div>
        """)
        
        # Hidden state (per browser session, not module globals)
        srt_path_state = gr.State(value=None)
        run_state = gr.State(value=None)

        problems = check_environment()
        if problems:
            gr.Markdown(
                "**Setup needed before the first run:**\n\n" + "\n".join(f"- {p}" for p in problems),
                elem_classes="status-box",
            )
        
        # ========================
        # PHASE 1: Transcribe & Translate
        # ========================
        with gr.Group(elem_classes="phase-card"):
            gr.Markdown("### Phase 1: Upload & Transcribe")
            
            with gr.Row():
                with gr.Column(scale=2):
                    video_input = gr.Video(
                        label="Upload Video",
                        sources=["upload"],
                        height=300,
                    )
                
                with gr.Column(scale=1):
                    source_lang = gr.Dropdown(
                        choices=get_source_language_choices(),
                        value=AUTO_DETECT,
                        label="Spoken Language",
                        info="Set it if the video starts with music or another language",
                        filterable=True,
                    )

                    target_lang = gr.Dropdown(
                        choices=get_language_choices(),
                        value="English (en)",
                        label="Target Subtitle Language",
                        info="The language you want the subtitles in",
                        filterable=True,
                    )

                    vocabulary = gr.Textbox(
                        label="Names and terms (optional)",
                        placeholder="e.g. Marco, Kubernetes, Al-Azhar",
                        info="Helps spell and translate them the same way every time",
                        lines=2,
                    )

                    sentence_mode = gr.Checkbox(
                        value=TRANSLATION_MODE == "sentences",
                        label="Translate whole sentences (experimental)",
                        info="Better grammar for languages with different word order; lines may shift slightly within a sentence",
                    )
                    
                    transcribe_btn = gr.Button(
                        "Generate Subtitles",
                        variant="primary",
                        size="lg",
                        elem_classes="primary-btn",
                    )
                    
                    status_display = gr.Markdown(
                        value="*Upload a video and click 'Generate Subtitles' to begin.*",
                        elem_classes="status-box",
                    )
        
        # ========================
        # PHASE 2: Review & Burn
        # ========================
        with gr.Group(elem_classes="phase-card"):
            gr.Markdown("### Phase 2: Review & Burn Subtitles")
            gr.Markdown(
                "*Review the generated SRT below. Edit any mistakes, then click 'Burn Subtitles' to embed them in the video.*",
            )
            
            review_table = gr.Dataframe(
                headers=REVIEW_HEADERS,
                label="Review: original and subtitle side by side (fix lines in the SRT editor below)",
                interactive=False,
                wrap=True,
                max_height=400,
                column_widths=["5%", "10%", "35%", "35%", "15%"],
            )

            source_srt_file = gr.File(label="Original-language SRT")

            srt_editor = gr.Textbox(
                label="SRT Subtitle Content (editable)",
                placeholder="Subtitles will appear here after transcription...",
                lines=15,
                max_lines=30,
                elem_classes="srt-editor",
                interactive=True,
            )
            
            burn_btn = gr.Button(
                "Burn Subtitles into Video",
                variant="secondary",
                size="lg",
                interactive=False,
                elem_classes="burn-btn",
            )
        
        # ========================
        # OUTPUT
        # ========================
        with gr.Group(elem_classes="phase-card"):
            gr.Markdown("### Output")
            
            with gr.Row():
                with gr.Column(scale=2):
                    output_video = gr.Video(
                        label="Subtitled Video",
                        height=350,
                    )
                
                with gr.Column(scale=1):
                    output_srt = gr.File(
                        label="Download SRT File",
                    )
                    output_status = gr.Markdown(
                        value="*Output will appear here after burning subtitles.*"
                    )
        
        # --- Footer ---
        gr.HTML("""
            <div class="footer-text">
                <p>Powered by <strong>Groq Whisper</strong> (transcription) & <strong>Google Gemini</strong> (translation) & <strong>FFmpeg</strong> (video processing)</p>
            </div>
        """)
        
        # ========================
        # EVENT HANDLERS
        # ========================
        
        # Phase 1: Transcribe
        transcribe_btn.click(
            fn=phase1_transcribe,
            inputs=[video_input, source_lang, target_lang, vocabulary, sentence_mode],
            outputs=[srt_editor, status_display, srt_path_state, burn_btn, review_table, source_srt_file, run_state],
        )
        
        # Phase 2: Burn subtitles
        burn_btn.click(
            fn=phase2_burn,
            inputs=[video_input, srt_editor, run_state],
            outputs=[output_video, output_srt, output_status],
        )
    
    return app


# --- Main entry point ---
if __name__ == "__main__":
    log_path = setup_logging()
    for problem in check_environment():
        logger.warning(problem)
    logger.info("Auto Subtitler starting on http://%s:%s (log: %s)", SERVER_HOST, SERVER_PORT, log_path)
    app = create_ui()
    app.queue()
    app.launch(
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
        share=False,
        show_error=True,
        inbrowser=True,
        allowed_paths=[OUTPUT_DIR],  # results live in output/, even if started from another folder
        theme=THEME,
        css=custom_css,
    )
