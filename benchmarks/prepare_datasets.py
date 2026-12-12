"""Fetch a pinned public FLEURS subset and construct clearly labeled test sets.

Only regular selected WAV members are copied; never extract archive paths.
FLEURS is read speech, NOT meeting or naturally code-switched Hinglish data.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import subprocess
import urllib.request
import wave

REVISION = "86d16aee3bf3cff25a23a354882b8e36a721f9b1"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}"
ROOT = Path(__file__).resolve().parent / "datasets"


def fetch(url):
    return urllib.request.urlopen(url, timeout=120)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(name, items, limitations):
    document = {"schema_version": 1, "name": name, "dataset": "google/fleurs",
                "revision": REVISION, "license": "CC-BY-4.0",
                "source": "https://huggingface.co/datasets/google/fleurs",
                "limitations": limitations, "items": items}
    (ROOT / f"{name}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2))


def prepare(minutes):
    ROOT.mkdir(parents=True, exist_ok=True)
    audio_dir = ROOT / "audio"
    audio_dir.mkdir(exist_ok=True)
    performance, accuracy, selected = [], [], {}
    for locale, language in [("en_us", "en"), ("hi_in", "hi")]:
        with fetch(f"{BASE}/data/{locale}/test.tsv") as response:
            metadata = response.read().decode("utf-8")
        rows = {row[1]: row for row in csv.reader(io.StringIO(metadata), delimiter="\t")}
        (ROOT / f"{locale}-metadata.sha256").write_text(hashlib.sha256(metadata.encode()).hexdigest() + "\n")
        items, elapsed = [], 0.0
        # Stream until enough speech is selected; avoid downloading an entire corpus.
        with fetch(f"{BASE}/data/{locale}/audio/test.tar.gz") as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    name = Path(member.name).name
                    if not member.isfile() or name not in rows:
                        continue
                    if member.size > 20 * 1024 * 1024:
                        raise ValueError("Unexpectedly large dataset member")
                    content = archive.extractfile(member).read()
                    path = audio_dir / f"{locale}-{name}"
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "wav",
                                    "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(path)],
                                   input=content, check=True, capture_output=True, timeout=30)
                    with wave.open(str(path)) as wav:
                        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                            raise ValueError("Unexpected FLEURS audio format")
                        duration = wav.getnframes() / wav.getframerate()
                    row = rows[name]
                    item = {"id": f"{locale}-{name}", "path": str(path.relative_to(ROOT)),
                            "reference": row[2], "reference_provenance": "FLEURS test.tsv raw transcription; not independently audited",
                            "language": language, "duration_seconds": duration,
                            "sha256": sha256(path), "source_sha256": hashlib.sha256(content).hexdigest(),
                            "gender_label": row[6],
                            "speaker_id": None, "synthetic": False, "expect_silence": False}
                    items.append(item)
                    elapsed += duration
                    if elapsed >= minutes * 60 / 2:
                        break
        if elapsed < minutes * 60 / 2:
            raise ValueError("Insufficient source audio; no qualifying performance manifest written")
        selected[language] = items
        accuracy.extend(items[:10])
        combined = audio_dir / f"performance-{locale}.wav"
        with wave.open(str(combined), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            for item in items:
                with wave.open(str(ROOT / item["path"]), "rb") as clip:
                    output.writeframes(clip.readframes(clip.getnframes()))
        performance.append({"id": f"performance-{locale}", "path": str(combined.relative_to(ROOT)),
                            "reference": " ".join(item["reference"] for item in items),
                            "language": language, "duration_seconds": elapsed,
                            "sha256": sha256(combined), "source_clips": items,
                            "synthetic": False, "constructed_sequence": True, "expect_silence": False})
        print(f"Prepared {locale}: {len(items)} clips, {elapsed:.2f}s", flush=True)
    limitations = ["Public read speech; concatenated clips are not natural meetings.",
                   "No speaker identifiers in selected TSV; gender labels do not prove speaker/accent coverage.",
                   "English and Hindi are separate; no verified naturally code-switched Hinglish corpus.",
                   "References are publisher annotations, not independently manually verified.",
                   "Accuracy subset overlaps performance source clips; this is evaluation, not a train/test split."]
    write_manifest("performance", performance, limitations)
    write_manifest("accuracy", accuracy, limitations)
    return selected


def edges(selected=None):
    import numpy as np
    audio_dir = ROOT / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261114)
    signals = [("silence", np.zeros(30 * 16000), "", True),
               ("noise", rng.normal(0, 0.015, 30 * 16000), "", True),
               ("music-tones", sum(0.02 * np.sin(2 * np.pi * f * np.arange(30 * 16000) / 16000)
                                   for f in (220, 277, 330)), "", True)]
    if selected:
        def samples(item):
            with wave.open(str(ROOT / item["path"]), "rb") as audio:
                return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2") / 32768.0
        en, hi = selected["en"][0], selected["hi"][0]
        speech = samples(en)
        signals.extend([
            ("quiet-speech", speech * 0.1, en["reference"], False),
            ("noisy-speech", speech + rng.normal(0, 0.015, len(speech)), en["reference"], False),
            ("long-pauses", np.concatenate([np.zeros(20 * 16000), speech, np.zeros(20 * 16000)]), en["reference"], False),
            ("constructed-language-switch", np.concatenate([speech, samples(hi)]), en["reference"] + " " + hi["reference"], False),
        ])
    items = []
    for name, signal, reference, silence in signals:
        path = audio_dir / f"edge-{name}.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes((np.clip(signal, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())
        items.append({"id": name, "path": str(path.relative_to(ROOT)), "reference": reference,
                      "language": None, "duration_seconds": len(signal) / 16000,
                      "sha256": sha256(path), "synthetic": True,
                      "expect_silence": name == "silence", "expect_no_speech": silence})
    write_manifest("edge-cases", items, ["Synthetic or transformed fixtures; no real-world accuracy claim.",
                                        "Concatenated languages do not represent natural Hinglish."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    if args.minutes < 30:
        parser.error("Performance dataset requires at least 30 minutes")
    selected = None if args.synthetic_only else prepare(args.minutes)
    edges(selected)
