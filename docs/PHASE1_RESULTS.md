# Phase 1 execution report

Measured source revision: `ab20a1919c932ec523d026513970b2f36741ae76`. Branch: `feat/meettrace-transcription-pipeline`, based on reviewed draft PR #1. `main` was not modified.

## Outcome

The current configuration reduced peak process memory by **55.78%**, but took **39.97% longer** than the original Whisper-small baseline. The 25% memory target is met on this dataset; the 30% speed target is not met. Quality acceptance is not established: inspect the language-specific and short-clip results below. No production-readiness claim is made.

## Repeated performance benchmark

Same Apple M3 CPU, 8 logical cores, 8 GiB RAM, four inference threads, one chunk worker, multilingual small models. Two fresh-process trials per engine, alternating order. Cached weights; model loading is timed. Dataset: 1,810.64 seconds (30.177 minutes), 171 public FLEURS source clips, concatenated into English/Hindi recordings. Values below are medians of two runs.

| Metric | Original Whisper-small | Faster-Whisper INT8 |
|---|---:|---:|
| Wall time (seconds) | 480.66 | 672.78 |
| Real-time factor | 0.27 | 0.37 |
| Peak process RSS (MiB) | 1899.32 | 839.89 |
| WER (%) | 54.75 | 44.92 |
| CER (%) | 39.47 | 31.95 |

| Trial | Baseline wall time | INT8 wall time |
|---|---:|---:|
| 1 | 468.46s | 663.08s |
| 2 | 492.86s | 682.48s |

### Language-specific accuracy on long sequences

| Language / metric | Original Whisper-small | INT8 |
|---|---:|---:|
| English WER | 39.01% | 19.29% |
| English CER | 35.08% | 16.36% |
| Hindi WER | 71.31% | 71.91% |
| Hindi CER | 44.74% | 50.70% |

## Separate accuracy subset

Twenty original clips (204.62 seconds), with publisher reference transcripts; no synthetic speech. This subset overlaps the source pool of the performance set and is not an independent held-out meeting corpus. References were not manually audited here.

| Metric | Original Whisper-small | Faster-Whisper INT8 |
|---|---:|---:|
| Wall time (seconds) | 60.42 | 99.20 |
| Real-time factor | 0.30 | 0.48 |
| Peak process RSS (MiB) | 1663.12 | 808.89 |
| WER (%) | 36.74 | 39.87 |
| CER (%) | 16.76 | 23.45 |

## Synthetic/transformed edge cases

Seven fixtures: silence, noise, tones, quiet speech, noisy speech, long pauses and a constructed English→Hindi switch. These results do not establish real-world robustness. Pure silence is measured separately from all expected non-speech fixtures.

| Measure | Original Whisper-small | INT8 |
|---|---:|---:|
| Pure-silence hallucination rate | 100.00% | 0.00% |
| Non-speech hallucination rate | 50.00% | 0.00% |
| quiet-speech WER | 5.26% | 5.26% |
| noisy-speech WER | 100.00% | 157.89% |
| long-pauses WER | 5.26% | 5.26% |
| constructed-language-switch WER | 100.00% | 27.91% |

Rates have small denominators: one pure-silence fixture repeated twice and three
non-speech fixtures repeated twice. WER can exceed 100% when inserted words add to
substitution/deletion errors; the 157.89% noisy-speech result is a real failure,
not a percentage-formatting error. Noise robustness is not established.

## Implementation and validation

- FFmpeg normalization/validation; windowed Silero ONNX VAD; bounded, coalesced speech chunks; source-relative timestamped segments; exact-duplicate filtering; optional Whisper and explicitly opted-in Sarvam translation.
- Streamlit and CLI integration, temporary-file cleanup, local size/duration limits, bounded CPU concurrency and API retries. Summaries/extraction/RAG remain available; live Mistral/Sarvam calls were not exercised.
- 60 local pytest checks passed, zero failures. Includes real FFmpeg/Silero/Chroma checks and mocked-service Streamlit regression. One existing LangChain embedding-wrapper deprecation warning remains.
- Twelve measured ASR trials completed without failures: four performance, four accuracy and four edge-case trials. Model checksums, audio checksums, settings, package/hardware versions, Git SHA, raw hypotheses and per-item scores are in the JSON reports.
- Python syntax checked for 3.10–3.12; actual test execution used Python 3.11.15. CI workflow is added; no hosted GitHub Actions result is claimed.

## Bottleneck and limitations

Preparation plus VAD took about 3.87 seconds in a separate preprocessing-only check; most end-to-end runtime is model inference. The optimized configuration uses beam size 5 versus the original decoding defaults, and 25-second speech chunks cause more decoder/encoder invocations than continuous ten-minute baseline inputs. These are likely contributors. The benchmark was not changed to meet the targets.

A separate 15-second Hindi-clip diagnostic, run after all timed trials, measured
about 4.83s of inference: roughly 2.94s in decoding and 1.75s across two encoder
calls (including language detection). Forcing `hi` removed one encoder call and
took about 3.72s, but **did not improve that clip's WER** (55.17% in both modes).
This single-clip profile is diagnostic evidence, not a new performance result.
Both auto and forced modes reported Hindi for this isolated clip. The long-sequence
INT8 output nevertheless contains 1,308 Arabic-script characters versus zero in
the Hindi reference. Chunk/context effects and language selection need further
investigation; this diagnostic does not prove a simple language-hint fix.

The FLEURS source is CC-BY-4.0 read speech, not natural meetings. Speaker identities/accent coverage are not verified. Real Hinglish, overlapping speakers and natural meeting noise remain unvalidated. The language-switch fixture is constructed; noise/tones and quiet-audio transformations are synthetic. Two repetitions on one host are not a broad hardware or statistical generalization; no CPU-affinity or thermal/power-state control was applied.

VAD/confidence filtering may reject quiet speech or admit hallucinations; there is no diarization/source separation. Sarvam timestamps are coarse chunk intervals and its output is English translation. PII redaction, authentication, tenant/date-filtered persistence and evidence-validated actions/decisions remain future work. Do not deploy the current local UI as a public multi-user service. No AWS resources were deployed and no cloud performance results are claimed.

## Changed files

- Pipeline: `core/transcription_types.py`, `core/speech.py`, `core/providers.py`, `core/transcription.py`, `utils/media.py`, and compatibility `core/transcriber.py`.
- Integration: `app.py`, `main.py`, `test.py`, `core/vector_store.py`; generated tracked bytecode removed.
- Validation: four test modules, `pytest.ini`, GitHub Actions workflow, dependency manifests.
- Evidence: benchmark preparation/runner/cache-check/test-report scripts, dataset provenance, machine-readable results, README and audit. Downloaded media/weights are excluded from Git.

## Next highest-priority improvement

Extend profiling across languages and evaluate chunk packing, language selection and beam settings on a separate development set. Preserve this benchmark and rerun unchanged recordings after any change; measure Hindi WER/CER separately so English gains cannot conceal regressions. Obtain consented natural meeting/Hinglish/overlap audio with manually verified references before accepting meeting quality. Phase 2 persistence/authentication is the next architectural phase; Phases 2–4 are not implemented by this branch.

## Evidence files

- `benchmarks/results/phase1-performance.json`
- `benchmarks/results/phase1-accuracy.json`
- `benchmarks/results/phase1-edge-cases.json`
- `benchmarks/results/phase1-tests.json`
- `benchmarks/results/phase1-environment.txt`
- `benchmarks/results/phase1-dataset.json`
- `benchmarks/results/phase1-inference-profile.json`

See `docs/RESUME_PHASE1.md` for four bullets limited to completed, verified Phase 1 work.
