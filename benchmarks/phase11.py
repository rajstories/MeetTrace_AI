"""Profile matched windows and screen a fixed matrix on the disjoint development set."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import unicodedata
from unittest.mock import patch

from benchmarks.run import ROOT, cached_models, cpu_model, file_hash, score, validate_manifest
from core.providers import LocalProvider, accepted_segment
from core.speech import speech_chunks
from core.transcription import bounded_map, place_segments
from core.transcription_types import SAMPLE_RATE, SpeechChunk, TranscriptionConfig, TranscriptSegment
from utils.media import prepare_audio, read_samples

# Each row is a separate process. The matched rows share the exact same WAV windows
# and decoding controls. Unspecified settings retain Phase 1 behavior.
MATRIX = {
    "p1": {},
    "matched-whisper": {"provider": "whisper", "layout": "fixed", "hint": True},
    "matched-int8": {"layout": "fixed", "hint": True},
    "vad-hint-b5": {"hint": True},
    "beam2": {"hint": True, "beam_size": 2},
    "beam1": {"hint": True, "beam_size": 1},
    "packed": {"hint": True, "beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2},
    "packed-auto": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True},
    "packed-greedy": {"beam_size": 1, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True},
    "packed-6threads": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True, "cpu_threads": 6},
    "packed-workers2": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True, "cpu_threads": 2, "workers": 2},
    "packed-fp32": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True, "compute_type": "float32"},
    "packed-batch2": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "shared_encoder": True, "batch_size": 2},
    "packed-batch2-hint": {"beam_size": 2, "chunk_seconds": 29.8, "pack_gap_seconds": 2, "hint": True, "batch_size": 2},
    "shared-b5": {"shared_encoder": True},
    "shared-b2": {"shared_encoder": True, "beam_size": 2},
    "shared-b1": {"shared_encoder": True, "beam_size": 1},
    "shared-b1-6threads": {"shared_encoder": True, "beam_size": 1, "cpu_threads": 6},
    "shared-b1-longer": {"shared_encoder": True, "beam_size": 1, "chunk_seconds": 29.8},
    "batch2-b1": {"shared_encoder": True, "beam_size": 1, "batch_size": 2},
    "en-hi-b1": {"shared_encoder": True, "beam_size": 1, "allowed_languages": ("en", "hi")},
    "en-hi-b1-6threads": {"shared_encoder": True, "beam_size": 1, "cpu_threads": 6, "allowed_languages": ("en", "hi")},
    "en-hi-b2": {"shared_encoder": True, "beam_size": 2, "allowed_languages": ("en", "hi")},
}
INITIAL_ROWS = tuple(MATRIX)[:14]

def now():
    return time.perf_counter()


def peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def script_count(text):
    return sum(unicodedata.name(char, "").startswith("ARABIC ") for char in text)


@contextmanager
def instrumentation(provider, timings, batch_size):
    """Wrap library calls outside the runtime pipeline. Encoder time nests in LID."""
    import threading
    lock = threading.Lock()
    traces = threading.local()
    records = {}
    model = provider.model

    def measure(obj, method, name, stack, after=None):
        original = getattr(obj, method)

        def run(*args, **kwargs):
            started = now()
            try:
                result = original(*args, **kwargs)
                if after:
                    after(result)
                return result
            finally:
                elapsed = now() - started
                with lock:
                    timings[name + "_seconds"] += elapsed
                    timings[name + "_calls"] += 1
        stack.enter_context(patch.object(obj, method, run))

    def language(result):
        ranking = list(result.items()) if isinstance(result, dict) else result
        batches = [ranking] if ranking and isinstance(ranking[0][0], str) else ranking
        traces.languages = [sorted(values, key=lambda pair: pair[1], reverse=True)[:5] for values in batches]

    def generated(results):
        traces.tokens.extend([result.sequences_ids[0] for result in results])

    def capture(call, index, audio):
        traces.tokens, traces.languages = [], []
        started = now()
        result = call(audio)
        with lock:
            records[index] = {"wall_seconds": now() - started, "languages": traces.languages,
                              "tokens": traces.tokens}
        return result

    with ExitStack() as stack:
        if provider.config.provider == "whisper":
            from whisper.decoding import DecodingTask
            measure(model.encoder, "forward", "encoder", stack)
            measure(DecodingTask, "_main_loop", "decoder", stack)
            measure(model, "detect_language", "language_detection", stack,
                    lambda result: language(result[1]))
        else:
            measure(model, "encode", "encoder", stack)
            measure(model, "generate_with_fallback", "decoder", stack)
            measure(model, "detect_language", "language_detection", stack,
                    lambda result: language(result[2]))
            # This wrapper exposes CTranslate2's language rankings and beam generation
            # even when the batch API performs them straight on encoded features.
            original_model = model.model
            class ModelTrace:
                def __getattr__(self, name):
                    return getattr(original_model, name)
            backend = ModelTrace()
            stack.enter_context(patch.object(model, "model", backend))
            if provider.config.shared_encoder:
                measure(backend, "detect_language", "language_detection", stack, language)
            if batch_size > 1:
                measure(backend, "generate", "decoder", stack, generated)
        original = model.transcribe

        def transcribe(*args, **kwargs):
            result = original(*args, **kwargs)
            if isinstance(result, dict):
                traces.tokens = [s["tokens"] for s in result["segments"]]
                return result
            segments, info = result
            if info.all_language_probs:
                language(info.all_language_probs)
            def consume():
                for segment in segments:
                    traces.tokens.append(segment.tokens)
                    yield segment
            return consume(), info

        stack.enter_context(patch.object(model, "transcribe", transcribe))
        yield capture, records


def transcribe_batch(provider, windows, batch_size):
    import numpy as np
    from faster_whisper import BatchedInferencePipeline

    if not 1 <= len(windows) <= batch_size:
        raise ValueError("ASR batch exceeds the configured limit")
    clips, offset = [], 0
    seek_to_index = {}
    for audio in windows:
        if not 1 <= len(audio) <= SAMPLE_RATE * 30:
            raise ValueError("ASR windows must be at most 30 seconds")
        start = offset / SAMPLE_RATE
        # The pinned batch API derives seek from the clip origin, independent
        # of any model-generated timestamp that could cross a batch seam.
        seek = int(start * provider.model.frames_per_second)
        if seek in seek_to_index:
            raise ValueError("Batch audio windows are too short to assign distinct timestamps")
        seek_to_index[seek] = len(clips)
        clips.append({"start": start, "end": (offset + len(audio)) / SAMPLE_RATE})
        offset += len(audio)
    options = provider._options()
    if options["language"] is None:
        options.update(language="en", multilingual=True)
    segments, _ = BatchedInferencePipeline(provider.model).transcribe(
        np.concatenate(windows), clip_timestamps=clips, vad_filter=False,
        without_timestamps=False, batch_size=len(windows), **options,
    )
    result = [[] for _ in clips]
    for segment in segments:
        index = seek_to_index[segment.seek]
        if accepted_segment(segment._asdict()):
            start = clips[index]["start"]
            result[index].append(TranscriptSegment(segment.start - start, segment.end - start, segment.text.strip()))
    return result


def hint_for(item):
    value = item.get("language_hint", item.get("language"))
    return value if value in {"en", "hi"} else None


def development_trial(manifest, name):
    settings = dict(MATRIX[name])
    layout = settings.pop("layout", "vad")
    hint = settings.pop("hint", False)
    batch_size = settings.pop("batch_size", 1)
    config = replace(TranscriptionConfig(), **settings)
    document = json.loads(manifest.read_text())
    if document["name"] != "phase11-development" or document["split"] != "dev":
        raise ValueError("The optimization matrix requires the disjoint development manifest")
    timings = defaultdict(float)
    started = now()
    cpu_started = time.process_time()
    provider = LocalProvider(config)
    initialization = now() - started
    items = []
    with instrumentation(provider, timings, batch_size) as (capture, records):
        for item in document["items"]:
            item_started = now()
            provider.config = replace(config, language=hint_for(item) if hint else None)
            with prepare_audio(str(manifest.parent / item["path"]), config) as prepared:
                preparation = now() - item_started
                partition_started = now()
                if layout == "fixed":
                    step = 25 * SAMPLE_RATE
                    count = round(prepared.duration * SAMPLE_RATE)
                    chunks = [SpeechChunk(start, min(start + step, count)) for start in range(0, count, step)]
                else:
                    chunks = list(speech_chunks(prepared.path, prepared.duration, config))
                partition = now() - partition_started
                infer = now()

                def process(entry):
                    index, group = entry
                    audio = [read_samples(prepared.path, chunk.start_sample, chunk.end_sample) for chunk in group]
                    if len(group) == 1 and batch_size == 1:
                        decoded = [capture(provider.transcribe, index, audio[0])]
                    else:
                        decoded = capture(lambda windows: transcribe_batch(provider, windows, batch_size), index, audio)
                    return [place_segments(out, chunk, prepared.source_offset) for out, chunk in zip(decoded, group)]

                groups = [chunks[i:i + batch_size] for i in range(0, len(chunks), batch_size)]
                predictions = [s for group in bounded_map(process, enumerate(groups), config.workers)
                               for window in group for s in window]
                inference = now() - infer
            text = " ".join(s.text for s in predictions)
            spans = []
            for span in item.get("reference_spans", []):
                lines = [s.text for s in predictions
                         if span["start"] <= (s.start + s.end) / 2 < span["start"] + span["duration_seconds"]]
                spans.append({**span, "metrics": score(span["reference"], " ".join(lines))})
            items.append({"id": item["id"], "language": item["language"], "language_hint": provider.config.language,
                          "preparation_seconds": preparation, "partition_seconds": partition, "inference_seconds": inference,
                          "speech_seconds": sum((c.end_sample - c.start_sample) / SAMPLE_RATE for c in chunks),
                          "groups": [{"bounds_seconds": [[c.start_sample / SAMPLE_RATE, c.end_sample / SAMPLE_RATE]
                                                         for c in group], **records[i]}
                                     for i, group in enumerate(groups)], "aligned_reference_spans": spans,
                          "segments": [asdict(s) for s in predictions], "arabic_script_characters": script_count(text),
                          "metrics": score(item["reference"], text)})
    wall = now() - started
    return {"row": name, "settings": {**asdict(config), "batch_size": batch_size}, "hint_by_item": hint, "layout": layout,
            "initialization_seconds": initialization, "wall_seconds": wall,
            "mean_busy_cpu_cores": (time.process_time() - cpu_started) / wall, "peak_rss_bytes": peak_bytes(),
            "stage_measurements": dict(timings), "items": items}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", choices=MATRIX, default=INITIAL_ROWS)
    parser.add_argument("--worker", choices=MATRIX)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    if args.worker:
        args.output.write_text(json.dumps(development_trial(manifest, args.worker), ensure_ascii=False))
        return
    document = validate_manifest(manifest)
    if document.get("split") != "dev":
        parser.error("Use only the development split")
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "cpu": cpu_model(),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "dataset_sha256": file_hash(manifest), "dataset": document, "model_artifacts": cached_models(),
              "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                                (Path(__file__).resolve(), ROOT / "core/providers.py", ROOT / "core/speech.py",
                                 ROOT / "core/transcription_types.py")},
              "trials": [], "failures": [],
              "methodology": "One fresh process per row; model reused across four items. Matched fixed windows use explicit language where known, beam 5, CPU INT8 versus FP32. Library instrumentation measures inclusive time; language detection may contain encoder time. CPU cores are process CPU seconds divided by wall time."}
    import tempfile
    with tempfile.TemporaryDirectory(prefix="meettrace-dev-") as directory:
        result = Path(directory) / "result.json"
        for name in args.rows:
            result.unlink(missing_ok=True)
            print(f"Development: {name}", flush=True)
            command = [sys.executable, "-m", "benchmarks.phase11", str(manifest), "--worker", name, "--output", str(result)]
            worker = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=1200)
            if worker.returncode == 0:
                trial = json.loads(result.read_text())
                report["trials"].append(trial)
                print(f"  {trial['wall_seconds']:.1f}s, RSS {trial['peak_rss_bytes'] / 1048576:.0f} MiB, "
                      + ", ".join(f"{i['language']} {i['metrics']['wer']:.1%}" for i in trial["items"]), flush=True)
            else:
                report["failures"].append({"row": name, "error": worker.stderr[-4000:]})
                print(worker.stderr[-1400:], flush=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if report["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
