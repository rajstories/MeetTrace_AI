"""Validated configuration and source-relative transcription records."""
from dataclasses import asdict, dataclass, field
import math
import os

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class TranscriptionConfig:
    provider: str = "faster-whisper"
    model: str = "small"
    language: str | None = None  # None detects language; don't force English on Hinglish
    workers: int = 1
    cpu_threads: int = 4
    beam_size: int = 5
    chunk_seconds: float = 25.0
    vad_window_seconds: float = 120.0
    vad_threshold: float = 0.35
    speech_pad_ms: int = 300
    min_silence_ms: int = 400
    gain_db: float = 0.0
    max_file_bytes: int = 512 * 1024 * 1024
    max_duration_seconds: float = 7200.0
    media_timeout_seconds: float = 600.0
    allow_external_audio: bool = False
    api_attempts: int = 3
    pack_gap_seconds: float = 0.8
    shared_encoder: bool = False
    compute_type: str = "int8"
    allowed_languages: tuple[str, ...] = ()

    def __post_init__(self):
        if self.provider not in {"faster-whisper", "whisper", "sarvam"}:
            raise ValueError("Unsupported transcription provider")
        for name, low, high in [
            ("workers", 1, 4), ("cpu_threads", 1, 64), ("beam_size", 1, 10),
            ("speech_pad_ms", 0, 1000), ("min_silence_ms", 100, 2000),
            ("api_attempts", 1, 5), ("max_file_bytes", 1, 2**40),
        ]:
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        for name, low, high in [
            ("chunk_seconds", 2, 30), ("vad_window_seconds", 30, 300),
            ("vad_threshold", 0.01, 0.99), ("gain_db", 0, 12), ("pack_gap_seconds", 0, 3),
            ("max_duration_seconds", 0.1, 86400), ("media_timeout_seconds", 1, 3600),
        ]:
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")
        if self.provider == "sarvam" and self.chunk_seconds > 25:
            raise ValueError("Sarvam chunks must be at most 25 seconds")
        if self.provider == "whisper" and self.workers != 1:
            raise ValueError("Legacy Whisper is serial; set workers=1")
        if self.compute_type not in {"int8", "float32"}:
            raise ValueError("Unsupported Faster-Whisper CPU compute type")
        if not isinstance(self.allowed_languages, (list, tuple)) or any(
                not isinstance(code, str) or not code for code in self.allowed_languages):
            raise ValueError("Allowed languages must be a list of language codes")
        object.__setattr__(self, "allowed_languages", tuple(self.allowed_languages))
        if self.allowed_languages and (self.provider != "faster-whisper" or not self.shared_encoder):
            raise ValueError("Restricted detection requires the Faster-Whisper shared encoder")
        if self.allowed_languages and self.language is not None:
            raise ValueError("Select a language hint or restricted automatic detection")

    @classmethod
    def from_env(cls, **overrides):
        values = dict(
            provider=os.getenv("MEETTRACE_PROVIDER", "faster-whisper"),
            model=os.getenv("WHISPER_MODEL", "small"),
            workers=int(os.getenv("MEETTRACE_WORKERS", "1")),
            cpu_threads=int(os.getenv("MEETTRACE_CPU_THREADS", "4")),
        )
        values.update(overrides)
        if values.get("language") == "en-hi":
            values.update(language=None, allowed_languages=("en", "hi"),
                          shared_encoder=True, beam_size=1)
        return cls(**values)


@dataclass(frozen=True)
class SpeechChunk:
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    timestamp_precision: str = "segment"


@dataclass
class TranscriptionResult:
    segments: list[TranscriptSegment]
    duration_seconds: float
    provider: str
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self):
        return " ".join(segment.text for segment in self.segments)

    def to_dict(self):
        return {**asdict(self), "text": self.text}
