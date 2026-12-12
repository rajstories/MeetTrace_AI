"""Paired, isolated-process baseline vs optimized CPU benchmark.

Example: python -m benchmarks.run benchmarks/datasets/performance.json --repeats 2
Downloads must be completed by `python -m benchmarks.warm_models` beforehand.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
WHISPER_SMALL_SHA256 = "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"


def cpu_model():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        if sys.platform.startswith("linux"):
            return next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name"))
    except (OSError, subprocess.SubprocessError, StopIteration):
        pass
    return platform.processor()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cached_models():
    """Never include downloading in an inference benchmark, or initiate it here."""
    cache = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    baseline = cache / "whisper/small.pt"
    if not baseline.is_file() or file_hash(baseline) != WHISPER_SMALL_SHA256:
        raise RuntimeError("Verified Whisper-small weights are not cached; run python -m benchmarks.warm_models first")
    from huggingface_hub import try_to_load_from_cache
    optimized = try_to_load_from_cache("Systran/faster-whisper-small", "model.bin")
    if not isinstance(optimized, str) or not Path(optimized).is_file():
        raise RuntimeError("Faster-Whisper-small weights are not cached; run python -m benchmarks.warm_models first")
    return {"whisper_small_sha256": WHISPER_SMALL_SHA256,
            "faster_whisper_small_sha256": file_hash(optimized),
            "faster_whisper_cached_path": optimized}


def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in text).split())


def score(reference, hypothesis):
    if reference is None or not normalize(reference):
        return None
    import jiwer
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    words = jiwer.process_words(reference, hypothesis)
    chars = jiwer.process_characters(reference, hypothesis)
    return {"wer": words.wer, "cer": chars.cer,
            "word_errors": words.substitutions + words.deletions + words.insertions,
            "reference_words": words.hits + words.substitutions + words.deletions,
            "character_errors": chars.substitutions + chars.deletions + chars.insertions,
            "reference_characters": chars.hits + chars.substitutions + chars.deletions}


def segment_checks(transcription):
    seen = set()
    previous = None
    duplicate_intervals = 0
    timestamp_errors = 0
    adjacent_repeated_phrases = 0
    for segment in transcription.segments:
        normalized = normalize(segment.text)
        key = (segment.start, segment.end, normalized)
        duplicate_intervals += key in seen
        seen.add(key)
        timestamp_errors += not 0 <= segment.start < segment.end
        if previous is not None:
            timestamp_errors += segment.start < previous.start
            adjacent_repeated_phrases += len(normalized.split()) >= 3 and normalized == normalize(previous.text)
        previous = segment
    return {"duplicate_intervals": duplicate_intervals, "timestamp_errors": timestamp_errors,
            "adjacent_repeated_phrases": adjacent_repeated_phrases}


def baseline_files(items, root, model_name, threads):
    """Original main@5d526a2 algorithm: pydub whole file, 10m chunks, Whisper defaults.

    Only CPU/thread selection and scoped temp cleanup are added for measurement.
    Input is local for both engines; download time is never part of ASR timing.
    """
    import torch
    import whisper
    from pydub import AudioSegment
    torch.set_num_threads(threads)
    model = None
    for item in items:
        with tempfile.TemporaryDirectory(prefix="meettrace-baseline-") as temp:
            audio = AudioSegment.from_file(root / item["path"])
            audio = audio.set_channels(1).set_frame_rate(16000)
            converted = Path(temp) / "converted.wav"
            audio.export(converted, format="wav")
            del audio
            audio = AudioSegment.from_wav(converted)
            paths = []
            for index, start in enumerate(range(0, len(audio), 600000)):
                chunk = audio[start:start + 600000]
                path = Path(temp) / f"chunk-{index}.wav"
                chunk.export(path, format="wav")
                paths.append(path)
            if paths:
                del chunk
            del audio
            if model is None:
                model = whisper.load_model(model_name, device="cpu")
            texts = [model.transcribe(str(path), task="transcribe")["text"] for path in paths]
            yield " ".join(texts).strip()


def run_worker(manifest, engine, model, threads, workers, candidate=None):
    # Each worker is a new process. Model loading and imports are timed, downloads
    # are disabled for Faster-Whisper and checked for Whisper by the parent.
    started = time.perf_counter()
    document = json.loads(manifest.read_text())
    items = document["items"]
    if engine == "baseline":
        texts = baseline_files(items, manifest.parent, model, threads)
        config = {"model": model, "device": "cpu", "cpu_threads": threads,
                  "chunk_seconds": 600, "decode_options": "original Whisper defaults; task=transcribe",
                  "baseline_commit": "5d526a20e0591b063b36c2922bcb4c2c40ef977c"}
    else:
        from core.transcription import transcribe_media
        from core.transcription_types import TranscriptionConfig
        from core.providers import make_provider
        config_object = TranscriptionConfig(**(candidate or {"model": model, "cpu_threads": threads, "workers": workers}))
        config = asdict(config_object)
        # Match the baseline's one-model-per-trial lifecycle across recordings.
        provider = None

        def factory(settings):
            nonlocal provider
            if provider is None:
                provider = make_provider(settings)
            return provider

        transcriptions = []

        def optimized_texts():
            for item in items:
                result = transcribe_media(str(manifest.parent / item["path"]), config_object, provider_factory=factory)
                transcriptions.append(result)
                yield result.text

        texts = optimized_texts()
    hypotheses = list(texts)
    elapsed = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results = []
    for index, (item, text) in enumerate(zip(items, hypotheses, strict=True)):
        results.append({"id": item["id"], "hypothesis": text,
                        "language": item.get("language"),
                        "metrics": score(item.get("reference"), text),
                        "expect_silence": item.get("expect_silence", False),
                        "expect_no_speech": item.get("expect_no_speech", item.get("expect_silence", False)),
                        "hallucinated_on_silence": bool(text.strip()) if item.get("expect_silence") else None,
                        "hallucinated_on_non_speech": bool(text.strip()) if item.get("expect_no_speech", item.get("expect_silence")) else None})
        if engine != "baseline":
            transcription = transcriptions[index]
            results[-1]["timings"] = transcription.timings
            results[-1]["segments"] = [asdict(segment) for segment in transcription.segments]
            results[-1]["segment_checks"] = segment_checks(transcription)
    return {"engine": engine, "wall_seconds": elapsed,
            "peak_process_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "config": config, "items": results}


def validate_manifest(path):
    document = json.loads(path.read_text())
    if not document.get("items"):
        raise ValueError("Empty benchmark dataset")
    for item in document["items"]:
        media = (path.parent / item["path"]).resolve()
        if not media.is_relative_to(path.parent.resolve()):
            raise ValueError("Dataset media must stay within its dataset directory")
        digest = hashlib.sha256(media.read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Dataset checksum mismatch for {item['id']}")
        # Do not trust user-written durations to satisfy the 30-minute gate.
        from core.transcription_types import TranscriptionConfig
        from utils.media import probe_media
        actual, _ = probe_media(media, TranscriptionConfig())
        if abs(actual - item["duration_seconds"]) > 0.1:
            raise ValueError(f"Dataset duration mismatch for {item['id']}")
    return document


def aggregate(trial, duration):
    scores = [item["metrics"] for item in trial["items"] if item["metrics"]]
    trial["rtf"] = trial["wall_seconds"] / duration
    trial["wer"] = sum(s["word_errors"] for s in scores) / sum(s["reference_words"] for s in scores) if scores else None
    trial["cer"] = sum(s["character_errors"] for s in scores) / sum(s["reference_characters"] for s in scores) if scores else None
    silence = [item for item in trial["items"] if item["expect_silence"]]
    trial["silence_hallucination_rate"] = sum(item["hallucinated_on_silence"] for item in silence) / len(silence) if silence else None
    non_speech = [item for item in trial["items"] if item.get("expect_no_speech")]
    trial["non_speech_hallucination_rate"] = sum(item["hallucinated_on_non_speech"] for item in non_speech) / len(non_speech) if non_speech else None
    trial["by_language"] = {}
    for language in sorted({item.get("language") for item in trial["items"] if item.get("language")}):
        labeled = [item["metrics"] for item in trial["items"] if item.get("language") == language and item["metrics"]]
        if labeled:
            trial["by_language"][language] = {
                "wer": sum(s["word_errors"] for s in labeled) / sum(s["reference_words"] for s in labeled),
                "cer": sum(s["character_errors"] for s in labeled) / sum(s["reference_characters"] for s in labeled),
            }
    return trial


def compare(trials, repeats, duration, synthetic):
    summary = {}
    for engine in ("baseline", "optimized"):
        values = [t for t in trials if t["engine"] == engine]
        if not values:
            continue
        summary[engine] = {key: statistics.median(t[key] for t in values if t.get(key) is not None)
                           if any(t.get(key) is not None for t in values) else None
                           for key in ("wall_seconds", "rtf", "peak_process_rss_bytes", "wer", "cer",
                                       "silence_hallucination_rate", "non_speech_hallucination_rate")}
    eligible = all(sum(t["engine"] == e for t in trials) == repeats for e in ("baseline", "optimized")) and repeats >= 2 and duration >= 1800 and not synthetic
    targets = {"speed_reduction_target": 0.30, "memory_reduction_target": 0.25,
               "eligible_30min_repeated_real_audio": eligible,
               "quality_acceptance": "requires review; no universal acceptable WER regression defined"}
    if len(summary) == 2:
        baseline, optimized = summary["baseline"], summary["optimized"]
        speed = 1 - optimized["wall_seconds"] / baseline["wall_seconds"]
        memory = 1 - optimized["peak_process_rss_bytes"] / baseline["peak_process_rss_bytes"]
        targets.update(wall_time_reduction=speed, peak_memory_reduction=memory,
                       speed_target_met=eligible and speed >= 0.30,
                       memory_target_met=eligible and memory >= 0.25,
                       wer_absolute_change=optimized["wer"] - baseline["wer"] if optimized["wer"] is not None and baseline["wer"] is not None else None)
    return summary, targets


def benchmark(args):
    import psutil
    path = Path(args.manifest).resolve()
    output = Path(args.output)
    if args.frozen_report and output.resolve() == args.frozen_report.resolve():
        raise ValueError("Choose a separate output path to preserve the frozen report")
    output.parent.mkdir(parents=True, exist_ok=True)
    document = validate_manifest(path)
    if args.frozen_report:
        frozen = json.loads(Path(args.frozen_report).read_text())
        if file_hash(path) != frozen["dataset_sha256"]:
            raise ValueError("Evaluation manifest differs from the frozen Phase 1 report")
    duration = sum(item["duration_seconds"] for item in document["items"])
    report = {"schema_version": 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
              "hardware": {"platform": platform.platform(), "processor": cpu_model(),
                           "logical_cpus": os.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
                           "total_ram_bytes": psutil.virtual_memory().total},
              "python": sys.version, "packages": {p: importlib.metadata.version(p) for p in
                         ("faster-whisper", "ctranslate2", "openai-whisper", "torch", "onnxruntime", "numpy", "jiwer")},
              "dataset": document, "dataset_sha256": file_hash(path),
              "frozen_manifest_verified": bool(args.frozen_report),
              "candidate": args.candidate_config,
              "duration_seconds": duration, "repeats": args.repeats, "trials": [], "failures": [],
              "methodology": "Fresh process per engine/trial; cached weights, cold model load included. Alternating engine order. Original baseline decoding defaults vs candidate settings recorded per trial. Process RSS is kernel high-water mark. Process-tree RSS is a 50ms sampled sum, not physical/PSS memory. WER/CER use NFC, casefold, punctuation removal and whitespace normalization. No AWS calls."}
    # Record source changes too: the commit alone does not identify uncommitted work.
    report["working_tree_diff_sha256"] = hashlib.sha256(subprocess.check_output(
        ["git", "diff", "HEAD"], cwd=ROOT)).hexdigest()
    report["source_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for folder in ("core", "utils", "benchmarks")
                               for p in (ROOT / folder).glob("*.py")}
    test_report = Path(args.test_report)
    if test_report.exists():
        checks = json.loads(test_report.read_text())
        report["tests"] = {"summary": checks.get("summary"), "provenance": checks.get("provenance"),
                           "report_sha256": hashlib.sha256(test_report.read_bytes()).hexdigest()}
    else:
        report["tests"] = None
    try:
        report["model_artifacts"] = cached_models()
    except RuntimeError as error:
        report["failures"].append({"stage": "model_preflight", "detail": str(error)})
        report["completed_trials"], report["failure_count"] = 0, 1
        report["summary"], report["targets"] = compare([], args.repeats, duration, False)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(str(error), file=sys.stderr)
        return 1
    for repeat in range(args.repeats):
        for engine in (("baseline", "optimized") if repeat % 2 == 0 else ("optimized", "baseline")):
            with tempfile.TemporaryDirectory(prefix="meettrace-trial-") as temp:
                result_path = Path(temp) / "result.json"
                command = [sys.executable, "-m", "benchmarks.run", str(path), "--worker", engine,
                           "--model", args.model, "--threads", str(args.threads), "--workers", str(args.workers),
                           "--output", str(result_path)]
                if args.candidate:
                    command.extend(["--candidate", str(Path(args.candidate).resolve())])
                print(f"Trial {repeat + 1}/{args.repeats}: {engine}", flush=True)
                host_before = {"available_ram_bytes": psutil.virtual_memory().available,
                               "load_average": os.getloadavg()}
                with (Path(temp) / "log").open("w+") as log:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log,
                                               env={**os.environ, "HF_HUB_OFFLINE": "1"})
                    peak_tree = 0
                    deadline = time.monotonic() + args.timeout
                    while process.poll() is None:
                        try:
                            parent = psutil.Process(process.pid)
                            peak_tree = max(peak_tree, sum(p.memory_info().rss for p in [parent] + parent.children(recursive=True)))
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                        if time.monotonic() > deadline:
                            for child in psutil.Process(process.pid).children(recursive=True):
                                child.kill()
                            process.kill()
                            process.wait()
                            break
                        time.sleep(0.05)
                    if process.returncode == 0 and result_path.exists():
                        trial = json.loads(result_path.read_text())
                        trial.update(repeat=repeat + 1, peak_sampled_process_tree_rss_bytes=peak_tree,
                                     host_before=host_before)
                        report["trials"].append(aggregate(trial, duration))
                        print(f"Finished {engine}: {trial['wall_seconds']:.2f}s", flush=True)
                    else:
                        log.seek(0)
                        report["failures"].append({"repeat": repeat + 1, "engine": engine,
                                                   "returncode": process.returncode, "detail": log.read()[-3000:]})
            report["summary"], report["targets"] = compare(report["trials"], args.repeats, duration,
                                                          any(i.get("synthetic") for i in document["items"]))
            report["completed_trials"] = len(report["trials"])
            report["failure_count"] = len(report["failures"])
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--worker", choices=["baseline", "optimized"])
    parser.add_argument("--model", default="small", choices=["small"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--output", default="benchmarks/results/benchmark.json")
    parser.add_argument("--candidate", type=Path, help="JSON file containing transcription settings")
    parser.add_argument("--frozen-report", type=Path, help="Require the Phase 1 manifest hash")
    parser.add_argument("--test-report", default="benchmarks/results/phase1-tests.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.candidate_config = json.loads(args.candidate.read_text()) if args.candidate else None
    if args.candidate_config is not None and (args.candidate_config.get("language") is not None
            or args.candidate_config.get("provider", "faster-whisper") != "faster-whisper"):
        parser.error("Paired benchmark candidates must transcribe locally in multilingual auto mode")
    if args.worker:
        Path(args.output).write_text(json.dumps(run_worker(Path(args.manifest), args.worker, args.model, args.threads, args.workers, args.candidate_config), ensure_ascii=False))
    else:
        sys.exit(benchmark(args))
