"""Summarize completed frozen Phase 1.1 evaluations without selecting a new candidate."""
import json
from pathlib import Path
import statistics
import unicodedata

from benchmarks.run import file_hash

DIRECTORY = Path(__file__).resolve().parent / "results"
ROOT = DIRECTORY.parents[1]


def read(name):
    return json.loads((DIRECTORY / f"{name}.json").read_text())


def median_language(report, engine, language, metric):
    values = []
    for trial in report["trials"]:
        if trial["engine"] != engine:
            continue
        scores = [item["metrics"] for item in trial["items"]
                  if item.get("language") == language and item["metrics"]]
        numerator, denominator = ("word_errors", "reference_words") if metric == "wer" else (
            "character_errors", "reference_characters")
        if scores:
            values.append(sum(score[numerator] for score in scores) /
                          sum(score[denominator] for score in scores))
    return statistics.median(values)


def summarize():
    fresh = {name: read(f"phase11-{name}") for name in ("performance", "accuracy", "edge-cases")}
    old = {name: read(f"phase1-{name}") for name in fresh}
    for name, report in fresh.items():
        if report.get("completed_trials") != 4 or report.get("failure_count") != 0:
            raise ValueError(f"{name} requires four successful trials")
        if report["dataset_sha256"] != old[name]["dataset_sha256"]:
            raise ValueError(f"{name} manifest changed")
        if report["candidate"] != fresh["performance"]["candidate"]:
            raise ValueError("Candidate settings differ between evaluations")
        if report["candidate"] != json.loads((ROOT / "benchmarks/phase11_candidate.json").read_text()):
            raise ValueError("Current candidate differs from the measured candidate")
        for recorded, original in zip(report["dataset"]["items"], old[name]["dataset"]["items"], strict=True):
            if recorded["sha256"] != original["sha256"]:
                raise ValueError("Evaluation audio hash changed")
    perf = fresh["performance"]["summary"]
    base, candidate = perf["baseline"], perf["optimized"]
    original = old["performance"]["summary"]["baseline"]
    historical_speed = 1 - candidate["wall_seconds"] / original["wall_seconds"]
    contemporary_speed = 1 - candidate["wall_seconds"] / base["wall_seconds"]
    historical_memory = 1 - candidate["peak_process_rss_bytes"] / original["peak_process_rss_bytes"]
    comparisons = []
    for dataset in ("performance", "accuracy"):
        for language in ("en", "hi"):
            entry = {"dataset": dataset, "language": language}
            for metric in ("wer", "cer"):
                entry[metric] = median_language(fresh[dataset], "optimized", language, metric)
                entry[f"phase1_{metric}"] = median_language(old[dataset], "optimized", language, metric)
                entry[f"whisper_{metric}"] = median_language(fresh[dataset], "baseline", language, metric)
                entry[f"historical_whisper_{metric}"] = median_language(old[dataset], "baseline", language, metric)
            comparisons.append(entry)
    checks = [item["segment_checks"] for report in fresh.values() for trial in report["trials"]
              if trial["engine"] == "optimized" for item in trial["items"]]
    arabic_counts = [sum(unicodedata.name(char, "").startswith("ARABIC ") for char in item["hypothesis"])
                    for trial in fresh["performance"]["trials"] if trial["engine"] == "optimized"
                    for item in trial["items"] if item.get("language") == "hi"]
    gates = {
        "historical_wall_time_reduction": historical_speed,
        "contemporary_wall_time_reduction": contemporary_speed,
        "historical_peak_memory_reduction": historical_memory,
        "stretch_runtime_met": candidate["wall_seconds"] <= 336.46,
        "historical_memory_met": historical_memory >= .25,
        "minimum_runtime_met": candidate["wall_seconds"] <= original["wall_seconds"],
        "no_measured_language_regression_vs_phase1": all(
            entry[metric] <= entry[f"phase1_{metric}"] for entry in comparisons for metric in ("wer", "cer")),
        "no_measured_language_regression_vs_original": all(
            entry[metric] <= entry[f"historical_whisper_{metric}"] for entry in comparisons for metric in ("wer", "cer")),
        "timestamp_errors": sum(check["timestamp_errors"] for check in checks),
        "duplicate_intervals": sum(check["duplicate_intervals"] for check in checks),
        "adjacent_repeated_phrases": sum(check["adjacent_repeated_phrases"] for check in checks),
        "hindi_arabic_script_characters_each_repeat": arabic_counts,
    }
    evidence = {"kind": "phase11_acceptance_summary", "reports_sha256": {
        name: file_hash(DIRECTORY / f"phase11-{name}.json") for name in fresh},
        "historical_whisper": original, "fresh_performance": perf, "gates": gates,
        "by_language": comparisons,
        "limitations": ["No predeclared numeric quality tolerance, so any WER/CER worsening is disclosed.",
                        "Phase 1 reports lack complete segments for a direct duplicate/timestamp rate comparison.",
                        "Two repetitions per engine on one host; development rows were screened once.",
                        "Natural Hinglish, meeting noise, overlapping speakers and diarization remain unverified."]}
    (DIRECTORY / "phase11-acceptance.json").write_text(json.dumps(evidence, indent=2))
    lines = ["## Frozen repeated evaluation", "",
             f"Measured source commit `{fresh['performance']['git_commit']}`. "
             "All three original manifests and audio hashes matched Phase 1. "
             "Each engine ran twice in a fresh process, with model reuse within a process, cached weights, "
             "model initialization included and alternating engine order. "
             "The selected bilingual configuration applied uniformly to all recordings.", "",
             "| Metric | Original Phase 1 Whisper | Fresh Whisper | Phase 1.1 candidate |",
             "|---|---:|---:|---:|"]
    for label, key, scale in [("Wall time (s)", "wall_seconds", 1), ("Peak RSS (MiB)", "peak_process_rss_bytes", 1/1048576),
                              ("WER (%)", "wer", 100), ("CER (%)", "cer", 100)]:
        lines.append(f"| {label} | {original[key]*scale:.2f} | {base[key]*scale:.2f} | {candidate[key]*scale:.2f} |")
    lines += ["", f"Against the original verified baseline, wall time changed by {-100*historical_speed:+.2f}% "
              f"and peak process RSS changed by {-100*historical_memory:+.2f}%. "
              f"The fresh paired wall-time reduction was {100*contemporary_speed:.2f}%. "
              "The historical and fresh comparisons are reported together because host conditions can change.", "",
              "| Dataset / language | Phase 1 INT8 WER / CER | Fresh Whisper WER / CER | Candidate WER / CER |",
              "|---|---:|---:|---:|"]
    for entry in comparisons:
        lines.append(f"| {entry['dataset']} / {entry['language']} | "
                     f"{100*entry['phase1_wer']:.2f} / {100*entry['phase1_cer']:.2f} | "
                     f"{100*entry['whisper_wer']:.2f} / {100*entry['whisper_cer']:.2f} | "
                     f"{100*entry['wer']:.2f} / {100*entry['cer']:.2f} |")
    lines += ["", "## Reliability and synthetic edges", "",
              "| Item | Fresh Whisper WER / CER | Candidate WER / CER |", "|---|---:|---:|"]
    edge = fresh["edge-cases"]
    for item in edge["dataset"]["items"]:
        if not item["reference"]:
            continue
        values = {}
        for engine in ("baseline", "optimized"):
            metrics = [next(i for i in t["items"] if i["id"] == item["id"])["metrics"]
                       for t in edge["trials"] if t["engine"] == engine]
            values[engine] = " / ".join(f"{100*statistics.median(m[key] for m in metrics):.2f}" for key in ("wer", "cer"))
        lines.append(f"| {item['id']} | {values['baseline']} | {values['optimized']} |")
    lines += ["", f"Pure-silence hallucination rate across the two repeats was "
              f"{edge['summary']['baseline']['silence_hallucination_rate']:.0%} for fresh Whisper and "
              f"{edge['summary']['optimized']['silence_hallucination_rate']:.0%} for the candidate. "
              f"The candidate had {gates['timestamp_errors']} invalid or reversed timestamp intervals, "
              f"{gates['duplicate_intervals']} duplicate time/text intervals and "
              f"{gates['adjacent_repeated_phrases']} adjacent repeated phrases of at least three words. "
              "Adjacent repetitions may be legitimate speech. Phase 1 stored transcript text without complete segment arrays, "
              "so a direct historical duplicate/timestamp rate comparison remains unavailable. Existing timestamp, silence, "
              "cleanup, retry and concurrency tests passed. The silence sample count is two and the noise/music fixtures "
              "are synthetic. These fixtures establish only their recorded behavior.", "",
              "## Acceptance", "", "\n".join(f"- `{key}` = `{value}`" for key, value in gates.items()), "",
              "The strict quality comparisons above expose every per-language WER/CER change. "
              "They are descriptive until an acceptable quality-regression threshold is agreed. "
              "Read speech with publisher transcripts and synthetic fixtures leave natural Hinglish and meeting accuracy unverified."]
    report_path = ROOT / "docs/PHASE11_RESULTS.md"
    prefix = report_path.read_text().split("\n## Frozen repeated evaluation")[0].rstrip()
    report_path.write_text(prefix + "\n\n" + "\n".join(lines) + "\n")
    tests = read("phase11-tests")["summary"]
    resume = ("Measured repeated CPU transcription time from "
              f"{original['wall_seconds']:.2f}s to {candidate['wall_seconds']:.2f}s on 30.18 minutes "
              f"of English/Hindi read speech using shared encoding and explicit bilingual detection, "
              f"with {100*historical_memory:.1f}% lower peak process memory; documented per-language quality limits "
              f"and verified {tests['passed']} automated regression checks.")
    (ROOT / "docs/RESUME_PHASE11.md").write_text("# Verified Phase 1.1 resume bullet\n\n- " + resume + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    summarize()
