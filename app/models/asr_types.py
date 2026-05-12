"""
ASR Result Types
Shared data classes for ASR results
"""

from typing import Optional, List, Dict, Any


class ASRSegment:
    """Result segment from ASR with timestamps"""
    def __init__(
        self,
        text: str,
        start: float,
        end: float,
        tokens: Optional[List[str]] = None,
        timestamps: Optional[List[float]] = None,
        logprobs: Optional[List[float]] = None,
    ):
        self.text = text.strip()
        self.start = start
        self.end = end
        self.tokens = tokens or []
        self.timestamps = timestamps or []
        self.logprobs = logprobs or []
        self.speaker: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "tokens": self.tokens,
            "timestamps": self.timestamps,
            "logprobs": self.logprobs,
            "speaker": self.speaker,
        }


class ASRResult:
    """Full ASR result with multiple segments"""
    def __init__(
        self,
        segments: List[ASRSegment],
        language: str = "auto",
        duration: float = 0.0,
    ):
        self.segments = segments
        self.language = language
        self.duration = duration

    @property
    def text(self) -> str:
        return " ".join(seg.text for seg in self.segments).strip()

    @property
    def words(self) -> List[Dict[str, Any]]:
        """Extract word-level timestamps from all segments"""
        words = []
        for seg in self.segments:
            if seg.tokens and seg.timestamps:
                for i, token in enumerate(seg.tokens):
                    if i < len(seg.timestamps):
                        word_start = seg.timestamps[i]
                        if i + 1 < len(seg.timestamps):
                            word_end = seg.timestamps[i + 1]
                        else:
                            word_end = seg.end
                        words.append({
                            "word": token.strip(),
                            "start": word_start,
                            "end": word_end,
                            "speaker": seg.speaker,
                        })
        return words
