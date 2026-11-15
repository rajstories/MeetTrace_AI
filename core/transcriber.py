"""Compatibility text-only API. New callers should use transcribe_media for timestamps.

The old public function names remain available. Hindi/Hinglish defaults to local
multilingual transcription; external translation now requires explicit opt-in.
"""
from core.transcription import transcribe_media
from core.transcription_types import TranscriptionConfig


def transcribe_chunk_whisper(chunk_path: str) -> str:
    return transcribe_media(chunk_path, TranscriptionConfig.from_env(provider="whisper", workers=1)).text


def transcribe_chunk_sarvam(chunk_path: str, *, allow_external_audio=False) -> str:
    return transcribe_media(chunk_path, TranscriptionConfig.from_env(
        provider="sarvam", allow_external_audio=allow_external_audio,
    )).text


def transcribe_chunk(chunk_path: str, language: str = "english", *, provider="faster-whisper",
                     allow_external_audio=False) -> str:
    hint = {"english": "en", "en": "en", "hindi": "hi", "hi": "hi"}.get(language.strip().lower())
    return transcribe_media(chunk_path, TranscriptionConfig.from_env(
        provider=provider, language=hint,
        allow_external_audio=allow_external_audio,
    )).text


def transcribe_all(chunks: list, language: str = "english", *, provider="faster-whisper",
                   allow_external_audio=False) -> str:
    return " ".join(transcribe_chunk(path, language, provider=provider,
                                    allow_external_audio=allow_external_audio)
                    for path in chunks).strip()
