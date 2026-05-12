"""
Response formatting utilities (JSON, verbose_json, SRT, VTT, text)
"""

import logging
from typing import List, Dict, Any, Optional, Tuple

from app.schemas import (
    TranscriptionSegment,
    TranscriptionWord,
    TranscriptionVerboseJsonResponse,
)

logger = logging.getLogger(__name__)


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp format: HH:MM:SS,mmm
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """
    Convert seconds to VTT timestamp format: HH:MM:SS.mmm
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def format_json(segments: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Format as simple JSON response: {"text": "..."}
    """
    text = " ".join(seg.get("text", "").strip() for seg in segments).strip()
    return {"text": text}


def format_text(segments: List[Dict[str, Any]]) -> str:
    """
    Format as plain text
    """
    text_parts = []
    for seg in segments:
        speaker = seg.get("speaker")
        seg_text = seg.get("text", "").strip()
        if seg_text:
            if speaker:
                text_parts.append(f"[{speaker}] {seg_text}")
            else:
                text_parts.append(seg_text)
    return " ".join(text_parts).strip()


def format_srt(segments: List[Dict[str, Any]]) -> str:
    """
    Format as SRT subtitle format
    """
    srt_parts = []
    for i, seg in enumerate(segments, 1):
        start = seg.get("start", 0.0)
        end = seg.get("end", start)
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker")

        if not text:
            continue

        if speaker:
            text = f"[{speaker}] {text}"

        srt_parts.append(
            f"{i}\n"
            f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
            f"{text}\n"
        )

    return "\n".join(srt_parts)


def format_vtt(segments: List[Dict[str, Any]]) -> str:
    """
    Format as WebVTT subtitle format
    """
    vtt_parts = ["WEBVTT\n"]

    for seg in segments:
        start = seg.get("start", 0.0)
        end = seg.get("end", start)
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker")

        if not text:
            continue

        if speaker:
            text = f"[{speaker}] {text}"

        vtt_parts.append(
            f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n"
            f"{text}\n"
        )

    return "\n".join(vtt_parts)


def format_tsv(segments: List[Dict[str, Any]]) -> str:
    """
    Format as TSV (tab-separated values)
    """
    tsv_parts = ["start\tend\ttext\tspeaker"]

    for seg in segments:
        start = seg.get("start", 0.0)
        end = seg.get("end", start)
        text = seg.get("text", "").strip()
        speaker = seg.get("speaker", "")
        tsv_parts.append(f"{start}\t{end}\t{text}\t{speaker}")

    return "\n".join(tsv_parts)


def format_verbose_json(
    segments: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    duration: float,
    language: str = "en",
    task: str = "transcribe",
) -> Dict[str, Any]:
    """
    Format as verbose_json response (OpenAI-compatible)
    """
    full_text = " ".join(seg.get("text", "").strip() for seg in segments).strip()

    # Format segments for OpenAI response
    openai_segments = []
    for idx, seg in enumerate(segments):
        openai_segments.append({
            "id": idx,
            "seek": int(seg.get("start", 0.0) * 100),
            "start": seg.get("start", 0.0),
            "end": seg.get("end", seg.get("start", 0.0)),
            "text": seg.get("text", "").strip(),
            "speaker": seg.get("speaker"),
            "tokens": [],
            "temperature": 0.0,
            "avg_logprob": 0.0,
            "compression_ratio": 0.0,
            "no_speech_prob": 0.0,
        })

    # Format words
    openai_words = None
    if words:
        openai_words = []
        for word_data in words:
            if "word" in word_data and "start" in word_data and "end" in word_data:
                word_entry = {
                    "word": word_data["word"].strip(),
                    "start": word_data.get("start", 0.0),
                    "end": word_data.get("end", 0.0),
                }
                if word_data.get("speaker"):
                    word_entry["speaker"] = word_data["speaker"]
                openai_words.append(word_entry)

    return {
        "task": task,
        "language": language,
        "duration": duration,
        "text": full_text,
        "segments": openai_segments,
        "words": openai_words,
    }


def asr_result_to_segments(
    asr_result: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Convert ASRResult to segments and words dicts.
    """
    segments = []
    words = []

    # Convert segments
    for seg in asr_result.segments:
        seg_dict = seg.to_dict()
        segments.append(seg_dict)

    # Extract words
    words = asr_result.words

    return segments, words
