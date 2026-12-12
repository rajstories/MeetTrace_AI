# Phase 1.1 inference optimization

The selected candidate uses Faster-Whisper small INT8, four CPU threads, one worker, beam size 1, and the original 25-second VAD layout. It is available in Streamlit as **English and Hindi only (experimental)** and in the CLI as `en-hi`. The mode restricts language detection before decoding only when explicitly selected. It uses Whisper's transcription task and preserves source-language output. The existing automatic mode and external Sarvam opt-in remain available.

## Root causes

The original Phase 1 INT8 path encoded a padded model window to detect its language, then encoded it again for transcription. On the four development inputs, Phase 1 made 25 encoder calls and 13 decoder calls for 12 speech windows. Input preparation took 0.35 seconds, VAD and partitioning took 0.45 seconds, model initialization took 0.75 seconds, encoder work took 21.63 seconds, and decoder work took 22.01 seconds. The inclusive language detection time was 11.92 seconds and includes encoder work. The process averaged 3.84 CPU cores. Benchmark inference includes a warm model across recordings, and the recorded initialization is paid once per process.

At identical 25-second audio boundaries with comparable beam-five decoding, temperature zero, and the same hints, original Whisper took 80.31 seconds and Faster-Whisper took 32.46 seconds. Original Whisper spent 71.94 seconds in decoding, compared with 21.40 seconds in CTranslate2. Original Whisper used 1.65 CPU cores on average and CTranslate2 used 3.88. The engines have different decoding implementations and do not generate identical tokens. Adding Phase 1 VAD and boundary policy to the matched Faster-Whisper run increased the number of windows from 7 to 12. That comparison measures both the speech layout and its effect on decoded output, separately from the 0.45 seconds spent computing VAD in the reference run. Original Whisper's full benchmark uses its shipped decoding defaults, so the matched beam-five control is a diagnostic.

In Phase 1, the seven windows below 10 seconds averaged 2.87 seconds per window, and the single window at least 20 seconds long took 8.14 seconds. The fixed-layout comparison had one window below 10 seconds, which took 1.20 seconds with INT8, and three windows at least 20 seconds, which averaged 6.24 seconds. Whisper pads even short windows for encoding, while decoder work also depends on generated token count. These duration bins are descriptive and have small sample counts.

The shared encoder reduced calls from 25 to 13, and language detection totaled 1.36 seconds in the beam-five control. In the same shared-encoder layout, decoder time was 22.77 seconds at beam five, 17.83 seconds at beam two and 13.38 seconds at beam one. The selected bilingual row took 24.40 seconds end to end, with 0.78 seconds for initialization, 11.05 seconds in the encoder, 1.32 seconds in the language classifier and 10.45 seconds in the decoder. Queue depth, memory and worker capacity retain their existing bounds.

## Hindi diagnostic

In a separate labeled Hindi development recording, the 53.108–64.012 second window selected Urdu at 0.570 versus Hindi at 0.413. The resulting Arabic-script span contributed to 103.2% WER on the enclosing reference utterance. Restricting the model's language choices to English and Hindi selected Hindi at a raw probability of 0.450 and reduced that aligned span's WER to 45.2%. These probabilities are the original scores before filtering and are not renormalized. A short 0.856-second window ranked Russian highest in unrestricted detection. Restricting the choices still missed the associated utterance, so language selection alone does not fix short or poorly detected speech. The reports preserve raw token IDs and ranked probabilities per inference window, source boundaries, and approximate alignment by segment midpoint. The Arabic-script count fell from 112 to zero on the Hindi development sequence.

## Development matrix

The matrix was measured on a pinned FLEURS development split. The two real-speech sequences use five clips per language and exclude Phase 1 source audio hashes and identical reference strings. The mixed and noise columns use a constructed English-to-Hindi switch and an English clip with added noise. Neither validates natural Hinglish or meeting audio. Each row runs once in a fresh process and reuses its model across the four inputs. Host load varied, particularly for the six-thread bilingual row. Compare the stage measurements and repeated evaluation when making runtime claims.

Each accuracy cell gives WER / CER in percent. RSS is peak process memory.

| Row | Seconds | MiB | English | Hindi | Constructed switch | Added noise |
|---|---:|---:|---:|---:|---:|---:|
| p1 | 46.64 | 925.1 | 14.9 / 3.2 | 66.2 / 39.6 | 28.9 / 9.4 | 100.0 / 100.0 |
| matched-whisper | 80.31 | 1840.3 | 29.9 / 21.9 | 51.1 / 24.4 | 62.2 / 50.2 | 100.0 / 100.0 |
| matched-int8 | 32.46 | 837.5 | 29.9 / 21.9 | 48.1 / 24.7 | 62.2 / 50.2 | 100.0 / 100.0 |
| vad-hint-b5 | 73.46 | 733.6 | 14.9 / 3.2 | 53.4 / 26.1 | 28.9 / 9.4 | 100.0 / 100.0 |
| beam2 | 46.50 | 738.8 | 16.1 / 3.5 | 56.4 / 26.1 | 35.6 / 10.3 | 133.3 / 73.1 |
| beam1 | 30.71 | 770.5 | 16.1 / 3.5 | 54.9 / 25.6 | 31.1 / 9.9 | 100.0 / 100.0 |
| packed | 65.90 | 758.2 | 32.2 / 21.5 | 56.4 / 26.1 | 100.0 / 100.0 | 133.3 / 73.1 |
| packed-auto | 72.04 | 768.9 | 32.2 / 21.5 | 69.2 / 40.4 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-greedy | 29.71 | 803.1 | 32.2 / 21.5 | 67.7 / 39.3 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-6threads | 54.91 | 761.7 | 32.2 / 21.5 | 69.2 / 40.4 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-workers2 | 64.20 | 1066.2 | 32.2 / 21.5 | 69.2 / 40.4 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-fp32 | 91.72 | 1392.0 | 31.0 / 21.3 | 55.6 / 29.6 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-batch2 | 36.65 | 1024.0 | 40.2 / 32.8 | 75.9 / 54.9 | 100.0 / 100.0 | 100.0 / 100.0 |
| packed-batch2-hint | 29.03 | 1002.9 | 40.2 / 32.8 | 63.2 / 40.6 | 100.0 / 100.0 | 133.3 / 73.1 |
| shared-b5 | 37.55 | 828.7 | 14.9 / 3.2 | 67.7 / 43.5 | 28.9 / 9.4 | 100.0 / 100.0 |
| shared-b2 | 33.22 | 743.1 | 16.1 / 3.5 | 69.2 / 40.4 | 35.6 / 10.3 | 100.0 / 100.0 |
| shared-b1 | 28.66 | 779.2 | 16.1 / 3.5 | 67.7 / 39.3 | 31.1 / 9.9 | 100.0 / 100.0 |
| shared-b1-6threads | 27.68 | 803.0 | 16.1 / 3.5 | 67.7 / 39.3 | 31.1 / 9.9 | 100.0 / 100.0 |
| shared-b1-longer | 71.51 | 872.3 | 16.1 / 3.5 | 67.7 / 39.3 | 31.1 / 9.9 | 100.0 / 100.0 |
| batch2-b1 | 25.34 | 906.9 | 16.1 / 3.5 | 75.2 / 54.8 | 31.1 / 9.9 | 100.0 / 100.0 |
| en-hi-b1 | 24.40 | 897.0 | 16.1 / 3.5 | 54.9 / 26.0 | 31.1 / 9.9 | 100.0 / 100.0 |
| en-hi-b1-6threads | 86.96 | 725.3 | 16.1 / 3.5 | 54.9 / 26.0 | 31.1 / 9.9 | 100.0 / 100.0 |
| en-hi-b2 | 28.91 | 775.3 | 16.1 / 3.5 | 56.4 / 26.4 | 35.6 / 10.3 | 133.3 / 73.1 |

The 29.8-second, two-second-gap rows packed 12 speech windows into 8 but produced worse English and mixed results. Increasing the duration cap alone produced the same transcript on this development set. Two-window batching and two workers were screened separately. The batch trials used more memory or degraded Hindi. Four threads and one worker were selected from the development timings. The experiments did not pin work to particular cores, and host-load variation limits causal conclusions about thread count. Language hints improved Hindi on this sample, and the fixed English/Hindi mode retained per-window switching. The lowest measured time among the bilingual rows was the four-thread, beam-one row. It improved on Phase 1's Hindi WER/CER, with small English and mixed-speech tradeoffs and no gain on the dev noise clip. This single candidate was committed before evaluating on frozen audio.

The development evidence is in `phase11-development.json`, `phase11-development-finalists.json`, and `phase11-development-en-hi.json`. The batch implementation lives in the benchmark and is excluded from the app configuration. Sarvam remains a separately authorized English translation service. There were no Sarvam requests, measured charges, or translation accuracy results in Phase 1.1.

## Frozen repeated evaluation

Measured source commit `0d1ce767a83c1c9d0cf0c30a089ab272a7a6b1b8`. All three original manifests and audio hashes matched Phase 1. Each engine ran twice in a fresh process, with model reuse within a process, cached weights, model initialization included and alternating engine order. The selected bilingual configuration applied uniformly to all recordings.

| Metric | Original Phase 1 Whisper | Fresh Whisper | Phase 1.1 candidate |
|---|---:|---:|---:|
| Wall time (s) | 480.66 | 461.32 | 384.49 |
| Peak RSS (MiB) | 1899.32 | 1767.05 | 800.64 |
| WER (%) | 54.75 | 53.88 | 40.15 |
| CER (%) | 39.47 | 37.63 | 25.90 |

Against the original verified baseline, wall time changed by -20.01% and peak process RSS changed by -57.85%. The fresh paired wall-time reduction was 16.65%. The historical and fresh comparisons are reported together because host conditions can change.

| Dataset / language | Phase 1 INT8 WER / CER | Fresh Whisper WER / CER | Candidate WER / CER |
|---|---:|---:|---:|
| performance / en | 19.29 / 16.36 | 39.01 / 35.08 | 16.40 / 13.22 |
| performance / hi | 71.91 / 50.70 | 69.54 / 40.68 | 65.15 / 41.14 |
| accuracy / en | 6.60 / 2.73 | 6.60 / 2.89 | 6.60 / 2.73 |
| accuracy / hi | 66.29 / 42.08 | 60.86 / 29.78 | 63.67 / 35.09 |

## Reliability and synthetic edges

| Item | Fresh Whisper WER / CER | Candidate WER / CER |
|---|---:|---:|
| quiet-speech | 5.26 / 1.01 | 5.26 / 1.01 |
| noisy-speech | 100.00 / 100.00 | 100.00 / 92.93 |
| long-pauses | 5.26 / 1.01 | 5.26 / 1.01 |
| constructed-language-switch | 76.74 / 59.49 | 27.91 / 10.65 |

Pure-silence hallucination rate across the two repeats was 100% for fresh Whisper and 0% for the candidate. The candidate had 0 invalid or reversed timestamp intervals, 0 duplicate time/text intervals and 0 adjacent repeated phrases of at least three words. Adjacent repetitions may be legitimate speech. Phase 1 stored transcript text without complete segment arrays, so a direct historical duplicate/timestamp rate comparison remains unavailable. Existing timestamp, silence, cleanup, retry and concurrency tests passed. The silence sample count is two and the noise/music fixtures are synthetic. These fixtures establish only their recorded behavior.

## Acceptance

- `historical_wall_time_reduction` = `0.2000793083790543`
- `contemporary_wall_time_reduction` = `0.16654943271899203`
- `historical_peak_memory_reduction` = `0.5784593995384862`
- `stretch_runtime_met` = `False`
- `historical_memory_met` = `True`
- `minimum_runtime_met` = `True`
- `no_measured_language_regression_vs_phase1` = `True`
- `no_measured_language_regression_vs_original` = `False`
- `timestamp_errors` = `0`
- `duplicate_intervals` = `0`
- `adjacent_repeated_phrases` = `0`
- `hindi_arabic_script_characters_each_repeat` = `[0, 0]`

The strict quality comparisons above expose every per-language WER/CER change. They are descriptive until an acceptable quality-regression threshold is agreed. Read speech with publisher transcripts and synthetic fixtures leave natural Hinglish and meeting accuracy unverified.
