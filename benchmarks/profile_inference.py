"""Single-clip diagnostic; never substitute its results for the paired benchmark."""
import argparse
import cProfile
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pstats
import subprocess
import time

from benchmarks.run import score
from core.providers import LocalProvider
from core.speech import speech_chunks
from core.transcription_types import TranscriptionConfig
from utils.media import prepare_audio, read_samples


def diagnose(manifest, item_id, comparison_language):
    document = json.loads(manifest.read_text())
    candidates = list(document['items'])
    for item in document['items']:
        candidates.extend(item.get('source_clips', []))
    item = next(item for item in candidates if item['id'] == item_id)
    config = TranscriptionConfig(max_duration_seconds=30)
    started = time.perf_counter()
    provider = LocalProvider(config)
    load_seconds = time.perf_counter() - started
    original = provider.model.transcribe
    detected = []

    def capture(*args, **kwargs):
        segments, info = original(*args, **kwargs)
        detected.append({'language': info.language, 'probability': info.language_probability,
                         'forced_language': kwargs.get('language')})
        return segments, info

    provider.model.transcribe = capture
    runs = []
    started = time.perf_counter()
    with prepare_audio(str(manifest.parent / item['path']), config) as prepared:
        preparation_seconds = time.perf_counter() - started
        started = time.perf_counter()
        chunks = list(speech_chunks(prepared.path, prepared.duration, config))
        vad_seconds = time.perf_counter() - started
        arrays = [read_samples(prepared.path, c.start_sample, c.end_sample) for c in chunks]
        for language in (None, comparison_language):
            provider.config = replace(config, language=language)
            detected.clear()
            profile = cProfile.Profile()
            started = time.perf_counter()
            profile.enable()
            segments = [segment for audio in arrays for segment in provider.transcribe(audio)]
            profile.disable()
            elapsed = time.perf_counter() - started
            text = ' '.join(s.text for s in segments)
            stats = pstats.Stats(profile)
            top = []
            for (file, line, function), (primitive, total, own, cumulative, callers) in sorted(
                    stats.stats.items(), key=lambda pair: pair[1][3], reverse=True)[:20]:
                top.append({'function': f'{Path(file).name}:{line}:{function}',
                            'calls': total, 'own_seconds': own, 'cumulative_seconds': cumulative})
            runs.append({'language_setting': language, 'inference_seconds': elapsed,
                         'detected_languages': list(detected), 'hypothesis': text,
                         'metrics': score(item['reference'], text), 'profile': top})
    return {'kind': 'single_clip_diagnostic_not_acceptance',
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'dataset_item': item,
            'config': asdict(config), 'model_load_seconds': load_seconds,
            'preparation_seconds': preparation_seconds, 'vad_seconds': vad_seconds,
            'runs': runs,
            'limitations': ['One read-speech clip, not a new benchmark result.',
                            'Model reused between diagnostic runs; timings include profiling overhead.',
                            'Forced-language probability is not an independent confidence estimate.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--item-id', required=True)
    parser.add_argument('--compare-language', default='hi')
    parser.add_argument('--output', type=Path, default=Path('benchmarks/results/phase1-inference-profile.json'))
    args = parser.parse_args()
    result = diagnose(args.manifest.resolve(), args.item_id, args.compare_language)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != 'runs'}, ensure_ascii=False))
    print(json.dumps([{key: value for key, value in run.items() if key not in ('profile', 'hypothesis')} for run in result['runs']], ensure_ascii=False, indent=2))
