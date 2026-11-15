"""Windowed Silero ONNX VAD with disjoint source-sample ownership."""
from core.transcription_types import SAMPLE_RATE, SpeechChunk
from utils.media import read_samples


def detect_speech(audio, config):
    # Faster-Whisper distributes the Silero ONNX model: no torch hub code loading.
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return get_speech_timestamps(audio, VadOptions(
        threshold=config.vad_threshold,
        min_speech_duration_ms=100,
        min_silence_duration_ms=config.min_silence_ms,
        speech_pad_ms=config.speech_pad_ms,
        max_speech_duration_s=config.chunk_seconds,
    ), sampling_rate=SAMPLE_RATE)


def _speech_intervals(path, duration, config, detector):
    """Keep one bounded VAD window in RAM; overlap is context, never decoded twice.

    Continuous speech is capped at chunk_seconds. At a VAD-window seam, disjoint
    ownership can force a cut; this is an explicit quality tradeoff to evaluate.
    """
    total = round(duration * SAMPLE_RATE)
    window = round(config.vad_window_seconds * SAMPLE_RATE)
    context = SAMPLE_RATE  # one second of context on each side of a VAD window
    limit = round(config.chunk_seconds * SAMPLE_RATE)
    previous_end = 0
    for start in range(0, total, window):
        end = min(start + window, total)
        read_start, read_end = max(0, start - context), min(total, end + context)
        audio = read_samples(path, read_start, read_end)
        intervals = detector(audio, config)
        for interval in sorted(intervals, key=lambda item: item["start"]):
            left = max(start, previous_end, read_start + int(interval["start"]))
            right = min(end, read_start + int(interval["end"]))
            while left < right:
                stop = min(left + limit, right)
                yield SpeechChunk(left, stop)
                previous_end = stop
                left = stop


def speech_chunks(path, duration, config, detector=detect_speech):
    """Coalesce nearby turns without collapsing their original timeline.

    Keep a bounded amount of real intervening silence when two speech intervals fit
    the maximum chunk length. This avoids a full decoder call for every phrase.
    """
    pending = None
    limit = round(config.chunk_seconds * SAMPLE_RATE)
    gap = round(config.pack_gap_seconds * SAMPLE_RATE)
    for chunk in _speech_intervals(path, duration, config, detector):
        if pending is not None:
            if (chunk.start_sample - pending.end_sample <= gap
                    and chunk.end_sample - pending.start_sample <= limit):
                pending = SpeechChunk(pending.start_sample, chunk.end_sample)
                continue
            yield pending
        pending = chunk
    if pending is not None:
        yield pending
