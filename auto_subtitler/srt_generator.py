"""
SRT Generator module.
Converts transcript segments to standard SRT subtitle format.
Handles line wrapping, timestamp formatting, and segment merging.
"""

import re
import unicodedata

import pysrt
from pysrt import SubRipItem, SubRipTime, SubRipFile
import os
from .config import OUTPUT_DIR


def seconds_to_srt_time(seconds: float) -> SubRipTime:
    """Convert seconds (float) to pysrt SubRipTime."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return SubRipTime(hours=hours, minutes=minutes, seconds=secs, milliseconds=millis)


# --- Line wrapping ---------------------------------------------------------
#
# Rules this implementation guarantees (each one is a unit test):
#   1. No word or character is ever dropped or duplicated.
#   2. Text that fits on one line is returned unchanged.
#   3. At most `max_lines` lines; when the text is longer than the budget the
#      lines overflow evenly rather than losing text (the reviewer and the
#      reading-speed check will flag it).
#   4. Lines are balanced, so a cue reads as two similar-width lines instead
#      of one full line and a one-word orphan.
#   5. Scripts written without spaces (Chinese, Japanese, Thai...) are broken
#      between characters, and full-width characters count as 2 columns.


def _char_width(ch: str) -> int:
    """Display width in columns: CJK full-width characters take two."""
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _text_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _is_unspaced_script(ch: str) -> bool:
    """True for characters of scripts that do not separate words with spaces."""
    code = ord(ch)
    return (
        0x0E00 <= code <= 0x0EFF      # Thai, Lao
        or 0x1000 <= code <= 0x109F   # Myanmar
        or 0x1780 <= code <= 0x17FF   # Khmer
        or 0x3040 <= code <= 0x30FF   # Hiragana, Katakana
        or 0x3400 <= code <= 0x4DBF   # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF   # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF   # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF   # Full-width forms
    )


def _tokenize(text: str, split_wider_than: int) -> list[tuple[str, bool]]:
    """
    Split text into unbreakable units as (unit, space_before) pairs.

    Space-separated words are units. A "word" of an unspaced script that is
    wider than `split_wider_than` columns (usually a whole Chinese or Japanese
    sentence, or a long Thai phrase) is split into single characters so the
    line can break inside it; shorter ones stay whole so Thai phrases are not
    cut needlessly. Combining marks (Thai vowels and tone marks) and punctuation stick
    to the previous unit so a line never starts with them.
    """
    units: list[tuple[str, bool]] = []
    for word in text.split():
        if _text_width(word) <= split_wider_than or not any(_is_unspaced_script(ch) for ch in word):
            units.append((word, True))
            continue

        first = True
        for ch in word:
            attach = (
                not first
                and units
                and (unicodedata.combining(ch) or unicodedata.category(ch).startswith("P")
                     or unicodedata.category(ch) == "Mn")
            )
            if attach:
                prev, space = units[-1]
                units[-1] = (prev + ch, space)
            else:
                units.append((ch, first))
            first = False
    return units


def _greedy_lines(units: list[tuple[str, bool]], width: int) -> list[str]:
    """Fill lines left to right up to `width` columns."""
    lines: list[str] = []
    current = ""
    for unit, space_before in units:
        if not current:
            current = unit
            continue
        candidate = current + (" " if space_before else "") + unit
        if _text_width(candidate) <= width:
            current = candidate
        else:
            lines.append(current)
            current = unit
    if current:
        lines.append(current)
    return lines


# Where a two-line cue is best broken, as in broadcast subtitle guidelines:
# after punctuation, or before a word that starts a clause; never after an
# article, preposition or other word that belongs with the next one.
_BREAK_AFTER = re.compile(r"[.!?…,;:،؛؟—–]['\"”’»)\]]*$")
_CLAUSE_STARTERS = frozenset(
    "and but or so because which that who when where while if then although though since until as".split()
)
_GLUE_WORDS = frozenset(
    "a an the of to in on at by for from with into onto my your his her its our their this that these those "
    "is are was were be not no very more most some any each every".split()
)
_WORD_CHARS = re.compile(r"[\W_]+", re.UNICODE)


def _break_penalty(before: str, after: str) -> float:
    if _BREAK_AFTER.search(before):
        return 0.0
    word_before = _WORD_CHARS.sub("", before).lower()
    word_after = _WORD_CHARS.sub("", after).lower()
    if word_before in _GLUE_WORDS:
        return 0.6
    if word_after in _CLAUSE_STARTERS:
        return 0.1
    if before[:1].isupper() and after[:1].isupper():
        return 0.35  # probably inside a name: "Nile | River"
    return 0.25


def _best_two_lines(units: list[tuple[str, bool]], width: int) -> list[str] | None:
    """The best place to break spaced text into two lines that both fit, or None."""
    words = [u for u, _ in units]
    best: tuple[float, int] | None = None
    for i in range(1, len(words)):
        first, second = " ".join(words[:i]), " ".join(words[i:])
        w1, w2 = _text_width(first), _text_width(second)
        if w1 > width or w2 > width:
            continue
        cost = abs(w1 - w2) / (w1 + w2) + _break_penalty(words[i - 1], words[i])
        if best is None or cost < best[0]:
            best = (cost, i)
    if best is None:
        return None
    return [" ".join(words[:best[1]]), " ".join(words[best[1]:])]


def wrap_text(text: str, max_chars_per_line: int = 42, max_lines: int = 2) -> str:
    """
    Wrap subtitle text to fit on screen without ever losing text.

    Args:
        text: The subtitle text to wrap.
        max_chars_per_line: Maximum columns per line (standard is ~42).
        max_lines: Maximum number of lines (standard is 2).

    Returns:
        Wrapped text with newlines.
    """
    text = " ".join(text.split())  # collapse existing newlines and runs of spaces
    if _text_width(text) <= max_chars_per_line:
        return text

    units = _tokenize(text, split_wider_than=max_chars_per_line // 2)
    total = _text_width(text)

    # Spaced text on two lines: choose the break a subtitler would choose.
    if max_lines == 2 and all(space for _, space in units):
        lines = _best_two_lines(units, max_chars_per_line)
        if lines:
            return "\n".join(lines)

    # Smallest width that fits the text in `max_lines` lines gives balanced
    # lines. Start at the theoretical minimum and widen until it fits. When
    # even max_chars_per_line is not enough we keep widening: overflowing a
    # line is visible and fixable in review, dropping words is not.
    width = max(1, -(-total // max_lines))  # ceil division
    widest_unit = max(_text_width(u) for u, _ in units)
    width = max(width, widest_unit)
    while True:
        lines = _greedy_lines(units, width)
        if len(lines) <= max_lines:
            return "\n".join(lines)
        width += 1


def merge_short_segments(segments: list, min_duration: float = 0.5, min_gap: float = 0.3) -> list:
    """
    Merge very short consecutive segments for better readability.
    
    Args:
        segments: List of transcript segments.
        min_duration: Minimum duration for a segment (seconds).
        min_gap: Maximum gap between segments to merge (seconds).
        
    Returns:
        List of merged segments.
    """
    if not segments:
        return segments
    
    merged = [segments[0]]
    
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        prev_duration = prev.end - prev.start
        
        # Merge if previous segment is very short and gap is small
        if prev_duration < min_duration and gap < min_gap:
            prev.end = seg.end
            prev.text = prev.text.rstrip() + " " + seg.text.lstrip()
            if getattr(prev, "source_text", "") or getattr(seg, "source_text", ""):
                prev.source_text = (prev.source_text.rstrip() + " " + seg.source_text.lstrip()).strip()
            # Keep review warnings from both halves (e.g. "untranslated").
            for flag in getattr(seg, "flags", []):
                if flag not in prev.flags:
                    prev.flags.append(flag)
        else:
            merged.append(seg)
    
    return merged


def generate_srt(
    segments: list,
    output_path: str = None,
    video_name: str = "output",
    merge: bool = True,
    max_chars_per_line: int = 42,
) -> str:
    """
    Generate an SRT file from transcript segments.
    
    Args:
        segments: List of transcript segments with .start, .end, .text attributes.
        output_path: Optional output file path. Auto-generated if None.
        video_name: Base name for auto-generated output path.
        merge: Merge very short segments first. Pass False when the caller has
            already merged, so cue numbers match the caller's list.
        max_chars_per_line: Line width for this video (see video_processor.subtitle_layout).
        
    Returns:
        Path to the generated SRT file.
    """
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, f"{video_name}.srt")
    
    if merge:
        segments = merge_short_segments(segments)
    
    # Create SRT file
    srt_file = SubRipFile()
    
    for i, seg in enumerate(segments):
        # Wrap text for readability
        wrapped_text = wrap_text(seg.text.strip(), max_chars_per_line=max_chars_per_line)
        
        item = SubRipItem(
            index=i + 1,
            start=seconds_to_srt_time(seg.start),
            end=seconds_to_srt_time(seg.end),
            text=wrapped_text
        )
        srt_file.append(item)
    
    # Save with UTF-8 encoding (critical for non-Latin scripts)
    srt_file.save(output_path, encoding="utf-8")
    
    return output_path


def srt_to_text(srt_path: str) -> str:
    """Read an SRT file and return its content as plain text."""
    with open(srt_path, "r", encoding="utf-8") as f:
        return f.read()


def text_to_srt_file(srt_text: str, output_path: str) -> str:
    """
    Save edited SRT text content to a file.
    Used when the user edits the SRT in the UI.
    
    Args:
        srt_text: The SRT content as a string.
        output_path: Where to save the file.
        
    Returns:
        Path to the saved SRT file.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_text)
    
    return output_path


def parse_srt_text(srt_text: str) -> SubRipFile:
    """
    Parse SRT text strictly, for validation before burning.

    pysrt's default silently skips broken blocks, which would make edited
    subtitles vanish from the video without any error. ERROR_RAISE surfaces
    the first broken block instead.
    """
    try:
        return SubRipFile.from_string(srt_text, error_handling=SubRipFile.ERROR_RAISE)
    except pysrt.Error as exc:
        detail = exc.args[1].strip().splitlines()[:3] if len(exc.args) > 1 else []
        raise ValueError("Broken subtitle block near: " + " / ".join(detail)) from exc
