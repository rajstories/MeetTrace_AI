"""End-to-end transcription, with bounded inference and original timestamps."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import time

from core.providers import make_provider
from core.speech import speech_chunks
from core.transcription_types import SAMPLE_RATE, TranscriptionConfig, TranscriptionResult, TranscriptSegment
from utils.media import prepare_audio, read_samples


def bounded_map(function, items, workers):
    """At most workers submitted jobs/arrays; preserve input order, propagate errors."""
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque()
        try:
            for _ in range(workers):
                item = next(iterator, None)
                if item is not None:
                    pending.append(executor.submit(function, item))
            while pending:
                yield pending.popleft().result()
                item = next(iterator, None)
                if item is not None:
                    pending.append(executor.submit(function, item))
        finally:
            for future in pending:
                future.cancel()


def place_segments(segments, chunk, source_offset):
    """Clip provider timestamps to the owning chunk; suppress exact duplicates only.

    Repeated phrases at different times are meaningful and must be preserved.
    """
    duration = (chunk.end_sample - chunk.start_sample) / SAMPLE_RATE
    origin = source_offset + chunk.start_sample / SAMPLE_RATE
    seen = set()
    result = []
    for segment in sorted(segments, key=lambda item: (item.start, item.end)):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            continue
        start, end = max(0.0, segment.start), min(duration, segment.end)
        text = segment.text.strip()
        if end <= start or not text:
            continue
        key = (start, end, " ".join(text.casefold().split()))
        if key not in seen:
            result.append(TranscriptSegment(origin + start, origin + end, text,
                                            segment.speaker, segment.timestamp_precision))
            seen.add(key)
    return result


def transcribe_media(source: str, config=None, *, provider_factory=make_provider,
                     chunker=speech_chunks):
    config = config or TranscriptionConfig.from_env()
    # Fail before acquiring media if external audio has not been authorized.
    if config.provider == "sarvam" and not config.allow_external_audio:
        raise ValueError("Enable external audio explicitly to use Sarvam AI")
    started = time.perf_counter()
    with prepare_audio(source, config) as prepared:
        prepared_at = time.perf_counter()
        chunks = iter(chunker(prepared.path, prepared.duration, config))
        first = next(chunks, None)
        if first is None:
            return TranscriptionResult([], prepared.duration, config.provider,
                {"preparation_seconds": prepared_at - started,
                 "total_seconds": time.perf_counter() - started},
                ["No speech detected; no transcription or downstream model call was made."])
        provider = provider_factory(config)
        loaded_at = time.perf_counter()

        def work(chunk):
            audio = read_samples(prepared.path, chunk.start_sample, chunk.end_sample)
            return place_segments(provider.transcribe(audio), chunk, prepared.source_offset)

        from itertools import chain
        segments = [segment for group in bounded_map(work, chain([first], chunks), config.workers)
                    for segment in group]
        warnings = ["No speaker diarization or source separation; overlapping speech can be missed."]
        if config.provider == "sarvam":
            warnings.append("Audio sent to Sarvam AI; English translation has chunk-level timestamps only.")
        return TranscriptionResult(segments, prepared.duration, config.provider, {
            "preparation_seconds": prepared_at - started,
            "initial_vad_and_model_load_seconds": loaded_at - prepared_at,
            "remaining_vad_and_inference_seconds": time.perf_counter() - loaded_at,
            "total_seconds": time.perf_counter() - started,
        }, warnings)
