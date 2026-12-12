import pytest

from benchmarks.run import aggregate, compare, normalize, score, cached_models


def test_multilingual_scoring_and_empty_hypothesis():
    assert normalize(" Hello,  दुनिया। ") == "hello दुनिया"
    assert score("hello world", "hello")["wer"] == .5
    assert score("नमस्ते दुनिया", "नमस्ते दुनिया")["cer"] == 0
    assert score("hello", "")["wer"] == 1
    assert score("", "hallucination") is None


def test_silence_metric_separate_from_wer():
    trial = {"wall_seconds": 2, "items": [
        {"metrics": None, "expect_silence": True, "hallucinated_on_silence": True},
        {"metrics": None, "expect_silence": True, "hallucinated_on_silence": False},
    ]}
    result = aggregate(trial, 4)
    assert result["silence_hallucination_rate"] == .5
    assert result["wer"] is None
    assert result["rtf"] == .5


def test_music_and_noise_do_not_pollute_pure_silence_metric():
    trial = {"wall_seconds": 1, "items": [
        {"metrics": None, "expect_silence": True, "hallucinated_on_silence": False,
         "expect_no_speech": True, "hallucinated_on_non_speech": False},
        {"metrics": None, "expect_silence": False, "hallucinated_on_silence": None,
         "expect_no_speech": True, "hallucinated_on_non_speech": True},
    ]}
    result = aggregate(trial, 60)
    assert result["silence_hallucination_rate"] == 0
    assert result["non_speech_hallucination_rate"] == .5


@pytest.mark.parametrize("duration, repeats, synthetic", [(1799, 2, False), (1800, 1, False), (1800, 2, True)])
def test_targets_never_accepted_for_insufficient_benchmark(duration, repeats, synthetic):
    trials = [{"engine": engine, "wall_seconds": elapsed, "peak_process_rss_bytes": memory,
               "rtf": .1, "wer": .1, "cer": .1, "silence_hallucination_rate": None}
              for _ in range(repeats) for engine, elapsed, memory in [("baseline", 100, 1000), ("optimized", 50, 500)]]
    _, targets = compare(trials, repeats, duration, synthetic)
    assert targets["speed_target_met"] is False
    assert targets["memory_target_met"] is False


def test_missing_weights_fail_before_benchmark_downloads(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="not cached"):
        cached_models()
