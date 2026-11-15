import math
from pathlib import Path
import threading
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests

from core.providers import SarvamProvider, ProviderError, accepted_segment
from core.speech import speech_chunks
from core.transcription import bounded_map, place_segments, transcribe_media
from core.transcription_types import SAMPLE_RATE, SpeechChunk, TranscriptSegment, TranscriptionConfig
from utils.media import MediaError, prepare_audio, youtube_url


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(np.zeros(3 * SAMPLE_RATE, dtype="<i2").tobytes())
    return path


@pytest.mark.parametrize("kwargs", [
    {"workers": 0}, {"workers": 5}, {"workers": True}, {"cpu_threads": 0},
    {"provider": "unknown"}, {"vad_threshold": 1}, {"vad_threshold": math.nan},
    {"gain_db": 13}, {"chunk_seconds": 31}, {"max_file_bytes": 0},
    {"provider": "whisper", "workers": 2}, {"provider": "sarvam", "chunk_seconds": 30},
])
def test_config_rejects_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        TranscriptionConfig(**kwargs)


@pytest.mark.integration
def test_real_silero_silence_skips_model_and_cleans(wav):
    factory = MagicMock(side_effect=AssertionError("ASR must not load for silence"))
    result = transcribe_media(str(wav), provider_factory=factory)
    assert result.text == ""
    assert result.segments == []
    assert result.duration_seconds == 3
    factory.assert_not_called()
    assert wav.exists()  # never delete caller's original file


@pytest.mark.integration
def test_preparation_cleanup_on_success_and_failure(wav):
    with prepare_audio(str(wav), TranscriptionConfig()) as prepared:
        path = prepared.path
        assert path.exists()
        assert prepared.duration == 3
    assert not path.exists()
    with pytest.raises(RuntimeError):
        with prepare_audio(str(wav), TranscriptionConfig()) as prepared:
            path = prepared.path
            raise RuntimeError("downstream failure")
    assert not path.exists()
    assert wav.exists()


@pytest.mark.integration
def test_malformed_and_over_limit_media(wav, tmp_path):
    invalid = tmp_path / "bad.wav"
    invalid.write_bytes(b"not audio")
    for path, config in [(invalid, TranscriptionConfig()),
                         (wav, TranscriptionConfig(max_file_bytes=1)),
                         (wav, TranscriptionConfig(max_duration_seconds=1))]:
        with pytest.raises(MediaError):
            with prepare_audio(str(path), config):
                pytest.fail("Invalid media accepted")


@pytest.mark.parametrize("url", ["http://youtube.com/watch?v=abcdefghijk", "https://127.0.0.1/x",
    "https://youtube.com.evil.test/watch?v=abcdefghijk", "https://youtube.com/playlist?list=x",
    "https://user:pass@youtube.com/watch?v=abcdefghijk", "https://youtube.com:443/watch?v=abcdefghijk"])
def test_url_restrictions(url):
    with pytest.raises(MediaError):
        youtube_url(url)


def test_youtube_canonicalization():
    assert youtube_url("https://youtu.be/abcdefghijk?t=90") == "https://www.youtube.com/watch?v=abcdefghijk"


def test_window_context_has_disjoint_ownership_and_bounded_reads():
    reads = []
    def read(path, start, end):
        reads.append((start, end))
        return np.zeros(end - start)
    def detector(audio, config):
        # Continuous speech straddling every window; force the maximum fallback.
        return [{"start": 0, "end": len(audio)}]
    config = TranscriptionConfig(vad_window_seconds=30, chunk_seconds=7)
    with patch("core.speech.read_samples", side_effect=read):
        chunks = list(speech_chunks("unused", 95, config, detector))
    assert chunks[0].start_sample == 0
    assert chunks[-1].end_sample == 95 * SAMPLE_RATE
    assert all(a.end_sample == b.start_sample for a, b in zip(chunks, chunks[1:]))
    assert all(c.end_sample - c.start_sample <= 7 * SAMPLE_RATE for c in chunks)
    assert max(end - start for start, end in reads) <= 32 * SAMPLE_RATE


def test_vad_gaps_and_duplicate_intervals_are_not_redecoded(wav):
    def detector(audio, config):
        return [{"start": 0, "end": 8000}, {"start": 4000, "end": 16000},
                {"start": 32000, "end": 48000}]
    chunks = list(speech_chunks(wav, 3, TranscriptionConfig(), detector))
    assert chunks == [SpeechChunk(0, 16000), SpeechChunk(32000, 48000)]


def test_source_timestamps_clipping_and_time_aware_deduplication():
    segments = [TranscriptSegment(-1, 1, " hello "), TranscriptSegment(-1, 1, "hello"),
                TranscriptSegment(1, 2, "hello"), TranscriptSegment(2, 99, "later"),
                TranscriptSegment(9, 10, "outside"), TranscriptSegment(math.nan, 1, "invalid")]
    result = place_segments(segments, SpeechChunk(160000, 208000), 2)
    assert [(s.start, s.end, s.text) for s in result] == [(12, 13, "hello"), (13, 14, "hello"), (14, 15, "later")]


def test_bounded_parallelism_and_order():
    release = threading.Event()
    produced = []
    def items():
        for i in range(10):
            produced.append(i)
            yield i
    def work(i):
        assert release.wait(timeout=5)
        return i
    result = []
    thread = threading.Thread(target=lambda: result.extend(bounded_map(work, items(), 2)))
    thread.start()
    try:
        import time
        deadline = time.monotonic() + 2
        while len(produced) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert produced == [0, 1]
    finally:
        release.set()
        thread.join(timeout=5)
    assert result == list(range(10))


def test_worker_failure_propagates_without_partial_success():
    def work(i):
        raise RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError, match="provider unavailable"):
        list(bounded_map(work, range(20), 2))


@pytest.mark.parametrize("segment, expected", [
    ({"text": ""}, False),
    ({"text": "thanks", "no_speech_prob": .9, "avg_logprob": -2}, False),
    ({"text": "quiet but confident", "no_speech_prob": .9, "avg_logprob": -.2}, True),
    ({"text": "repeat", "compression_ratio": 3}, False),
    ({"text": "mixed हिंदी English", "avg_logprob": -.4}, True),
    ({"text": "invalid", "avg_logprob": float("nan")}, False),
])
def test_hallucination_filter(segment, expected):
    assert accepted_segment(segment) is expected


def test_external_audio_requires_explicit_opt_in_before_io(wav):
    with pytest.raises(ValueError, match="explicitly"):
        transcribe_media(str(wav), TranscriptionConfig(provider="sarvam"))
    with pytest.raises(ProviderError, match="opt-in"):
        SarvamProvider(TranscriptionConfig(provider="sarvam"))


def response(status, payload=None):
    result = MagicMock(status_code=status)
    result.json.return_value = payload or {"transcript": "hello"}
    return result


def test_sarvam_retries_timeout_and_429_reads_key_at_call_time(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    busy, ok = response(429), response(200)
    post = MagicMock(side_effect=[requests.Timeout(), busy, ok])
    sleep = MagicMock()
    provider = SarvamProvider(TranscriptionConfig(provider="sarvam", allow_external_audio=True), post=post, sleep=sleep)
    result = provider.transcribe(np.zeros(SAMPLE_RATE))
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2]
    assert result == [TranscriptSegment(0, 1, "hello", timestamp_precision="chunk")]
    assert post.call_args.kwargs["headers"]["api-subscription-key"] == "test-key"
    assert post.call_args.kwargs["allow_redirects"] is False
    busy.close.assert_called_once()
    ok.close.assert_called_once()


@pytest.mark.parametrize("status", [400, 401, 403, 302])
def test_sarvam_permanent_errors_not_retried_or_logged(monkeypatch, status):
    monkeypatch.setenv("SARVAM_API_KEY", "secret")
    post = MagicMock(return_value=response(status))
    provider = SarvamProvider(TranscriptionConfig(provider="sarvam", allow_external_audio=True), post=post)
    with pytest.raises(ProviderError) as error:
        provider.transcribe(np.zeros(SAMPLE_RATE))
    assert "secret" not in str(error.value)
    assert post.call_count == 1


def test_sarvam_retry_exhaustion_and_bad_payload(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "secret")
    for post in [MagicMock(return_value=response(503)), MagicMock(return_value=response(200, {"wrong": "field"}))]:
        provider = SarvamProvider(TranscriptionConfig(provider="sarvam", allow_external_audio=True), post=post, sleep=lambda _: None)
        with pytest.raises(ProviderError):
            provider.transcribe(np.zeros(SAMPLE_RATE))
    assert post.call_count == 1


@pytest.mark.integration
def test_pipeline_mock_asr_preserves_offset_and_cleans(wav):
    captured = []
    def chunker(path, duration, config):
        captured.append(path)
        return iter([SpeechChunk(16000, 32000)])
    provider = MagicMock()
    provider.transcribe.return_value = [TranscriptSegment(0, .5, "meeting evidence")]
    result = transcribe_media(str(wav), provider_factory=lambda _: provider, chunker=chunker)
    assert result.segments[0].start == 1
    assert result.segments[0].end == 1.5
    assert not captured[0].exists()


def test_empty_transcript_never_reaches_llm():
    import main
    with patch.object(main, "transcribe_media", return_value=MagicMock(text="")), \
         patch.object(main, "generate_title") as title, patch.object(main, "summarize") as summary:
        with pytest.raises(ValueError, match="No speech"):
            main.run_pipeline("anything.wav")
        title.assert_not_called()
        summary.assert_not_called()

def test_faster_whisper_uses_int8_cpu_and_safe_decoding():
    from core.providers import LocalProvider
    raw = MagicMock()
    raw._asdict.return_value = {"start": 0, "end": 1, "text": "hello"}
    with patch("faster_whisper.WhisperModel") as model:
        model.return_value.transcribe.return_value = (iter([raw]), None)
        provider = LocalProvider(TranscriptionConfig(workers=2, cpu_threads=3))
        result = provider.transcribe(np.zeros(SAMPLE_RATE))
    model.assert_called_once_with("small", device="cpu", compute_type="int8", cpu_threads=3, num_workers=2)
    options = model.return_value.transcribe.call_args.kwargs
    assert options["language"] is None
    assert options["condition_on_previous_text"] is False
    assert options["vad_filter"] is False  # no second timestamp-remapping VAD pass
    assert result[0].text == "hello"


def test_shared_encoder_detects_each_window_and_preserves_explicit_hindi():
    from dataclasses import replace
    from core.providers import LocalProvider

    with patch("faster_whisper.WhisperModel") as model:
        model.return_value.transcribe.return_value = ([], None)
        provider = LocalProvider(TranscriptionConfig(shared_encoder=True))
        provider.transcribe(np.zeros(SAMPLE_RATE))
        options = model.return_value.transcribe.call_args.kwargs
        assert options["multilingual"] is True
        assert options["task"] == "transcribe"
        provider.config = replace(provider.config, language="hi")
        provider.transcribe(np.zeros(SAMPLE_RATE))
        options = model.return_value.transcribe.call_args.kwargs
        assert options["language"] == "hi"
        assert not options.get("multilingual", False)


def test_restricted_language_mode_keeps_full_rank_order_among_selected_languages():
    from core.providers import RestrictedLanguageDetection

    backend = MagicMock()
    backend.detect_language.return_value = [
        [("<|ur|>", .57), ("<|hi|>", .41), ("<|en|>", .02)],
        [("<|en|>", .92), ("<|hi|>", .08)],
    ]
    restricted = RestrictedLanguageDetection(backend, ("en", "hi"))
    result = restricted.detect_language("encoded batch")
    assert [ranking[0] for ranking in result] == [("<|hi|>", .41), ("<|en|>", .92)]
    backend.detect_language.assert_called_once_with("encoded batch")


def test_bilingual_mode_is_explicit_and_matches_frozen_candidate():
    import json
    from pathlib import Path
    from dataclasses import asdict

    config = TranscriptionConfig.from_env(language="en-hi", provider="faster-whisper",
                                          model="small", workers=1, cpu_threads=4)
    candidate_path = Path(__file__).resolve().parents[1] / "benchmarks/phase11_candidate.json"
    assert json.loads(json.dumps(asdict(config))) == json.loads(candidate_path.read_text())
    assert not TranscriptionConfig().allowed_languages


@pytest.mark.parametrize("selection, hint", [("hindi", "hi"), ("hi", "hi"), ("hinglish", None)])
def test_cli_uses_explicit_hindi_hint_and_keeps_mixed_auto(selection, hint):
    import main
    with patch.object(main, "transcribe_media", return_value=MagicMock(text="")) as transcribe:
        with pytest.raises(ValueError, match="No speech"):
            main.run_pipeline("media.wav", selection)
    assert transcribe.call_args.args[1].language == hint

@pytest.mark.integration
def test_video_audio_offset_preserved(wav, tmp_path):
    import subprocess
    video = tmp_path / "offset.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=32x32:r=1:d=5", "-itsoffset", "2", "-i", str(wav),
                    "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True, capture_output=True)
    with prepare_audio(str(video), TranscriptionConfig()) as prepared:
        # AAC encoder priming can move the first packet by about 64ms.
        assert 1.9 < prepared.source_offset < 2.1

def test_noisy_mock_input_not_a_real_accuracy_claim():
    # Verify filtering's limits explicitly: confident noise hallucinations pass.
    assert accepted_segment({"text": "invented", "no_speech_prob": .1, "avg_logprob": -.1})
