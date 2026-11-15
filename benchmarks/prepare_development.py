"""Prepare the pinned FLEURS development split, separate from all Phase 1 evaluation audio."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import wave

import numpy as np

from benchmarks.prepare_datasets import BASE, ROOT, REVISION, fetch, sha256


def write_audio(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)


def prepare():
    destination = ROOT / "audio" / "dev"
    destination.mkdir(parents=True, exist_ok=True)
    # Fail if any source clips, text prompts or generated artifacts overlap held-out inputs.
    evaluation = json.loads((ROOT / "performance.json").read_text())
    held_out = [clip for item in evaluation["items"] for clip in item["source_clips"]]
    excluded = {item["reference"] for item in held_out}
    excluded_hashes = {item["source_sha256"] for item in held_out}
    items, selected = [], {}
    for locale, language in (("en_us", "en"), ("hi_in", "hi")):
        with fetch(f"{BASE}/data/{locale}/dev.tsv") as response:
            rows = {row[1]: row for row in csv.reader(io.StringIO(response.read().decode()), delimiter="\t")}
        clips, used_prompts = [], set()
        with fetch(f"{BASE}/data/{locale}/audio/dev.tar.gz") as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    name = Path(member.name).name
                    row = rows.get(name)
                    if not member.isfile() or not row or member.size > 20 * 1024**2:
                        continue
                    reference = row[2]
                    if reference in excluded or row[0] in used_prompts:
                        continue
                    data = archive.extractfile(member).read()
                    source_hash = hashlib.sha256(data).hexdigest()
                    if source_hash in excluded_hashes:
                        continue
                    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0",
                                          "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
                                         input=data, capture_output=True, check=True, timeout=30).stdout
                    duration = len(pcm) / 32000
                    if not 4 <= duration <= 22:
                        continue
                    clips.append((pcm, {"id": name,
                                        "duration_seconds": duration, "reference": reference, "source_sha256": source_hash}))
                    used_prompts.add(row[0])
                    if len(clips) == 5:
                        break
        if len(clips) != 5:
            raise RuntimeError(f"Insufficient disjoint development audio for {locale}")
        selected[language] = clips
        pcm = bytearray()
        for data, clip in clips:
            clip["start"] = len(pcm) / 32000
            pcm.extend(data)
            pcm.extend(bytes(16000))  # 0.5 seconds between development utterances
        items.append(save(destination, f"dev-{language}", pcm, language,
                          " ".join(c["reference"] for _, c in clips),
                          reference_spans=[c for _, c in clips]))
    en, hi = selected["en"][0], selected["hi"][0]
    items.append(save(destination, "dev-switch", en[0] + bytes(38400) + hi[0], "mixed",
                      en[1]["reference"] + " " + hi[1]["reference"], synthetic=True))
    signal = np.frombuffer(en[0], dtype="<i2").astype(np.float32)
    noise = np.random.default_rng(317).normal(0, 400, len(signal))
    items.append(save(destination, "dev-noise", np.clip(signal + noise, -32768, 32767).astype("<i2").tobytes(),
                      "noise", en[1]["reference"], language_hint="en", synthetic=True))
    document = {"name": "phase11-development", "dataset": "google/fleurs", "revision": REVISION,
                "split": "dev", "license": "CC-BY-4.0",
                "selection": "First five eligible distinct clips per language in archive order, excluding Phase 1 prompts and audio hashes.",
                "items": items}
    (ROOT / "development.json").write_text(json.dumps(document, ensure_ascii=False, indent=2))
    print([(item["id"], item["duration_seconds"]) for item in items], flush=True)


def save(destination, name, pcm, language, reference, **metadata):
    path = destination / f"{name}.wav"
    write_audio(path, pcm)
    return {"id": name, "path": str(path.relative_to(ROOT)), "language": language,
            "duration_seconds": len(pcm) / 32000, "sha256": sha256(path),
            "reference": reference, "synthetic": metadata.pop("synthetic", False), **metadata}


if __name__ == "__main__":
    prepare()
