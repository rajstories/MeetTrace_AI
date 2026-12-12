# MeetTrace AI

A local meeting/video assistant with timestamped speech transcription, Mistral
summaries, action/decision/question extraction, and meeting-scoped Chroma Q&A.
The inference foundation builds on the reviewed reliability branch. Local
authenticated meeting memory is available in the sidebar. Production security
evaluation remains open. See [audit and implementation sequence](docs/AUDIT.md).

Phase 1.1 adds an experimental **English and Hindi only** transcription mode.
It restricts language selection to those two languages and reuses the encoder
output within each speech window. Its settings and evaluation are documented in
[the Phase 1.1 report](docs/PHASE11_RESULTS.md).

## Setup

Python 3.10–3.12 and system FFmpeg/ffprobe are required. Recommended: Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
pip install -r requirements-phase1.txt -r requirements-test.txt
# macOS: brew install ffmpeg; Ubuntu: sudo apt-get install ffmpeg
cp -n .env.example .env
streamlit run app.py
# Or: python main.py
```

Set `MISTRAL_API_KEY` for summaries, extraction and chat. `SARVAM_API_KEY` is
optional and read when that provider is explicitly selected. No AWS credentials
are required, no AWS resources are deployed, and no cloud acceptance claim is made.
The original `Requirements.txt` remains available; the smaller Phase 1 manifest
avoids unrelated export/translation extras that have no current implementation.

First local use downloads Whisper/Faster-Whisper model weights and MiniLM embedding
weights. Later inference can run offline with cached weights. Full analysis still
requires Mistral. CPU thread/worker limits apply per transcription invocation,
not across concurrent Streamlit sessions; default to one worker on small machines.
The cache exports above reuse the verified small-model weights already prepared
in this checkout. Keep those exports for benchmark and transcription commands.

## Actual data flow

```mermaid
flowchart LR
    A[Local audio/video or YouTube] --> B[Private temporary directory]
    B --> C[FFprobe validation + FFmpeg mono 16 kHz PCM]
    C --> D[Windowed Silero ONNX speech detection]
    D --> E[Bounded speech chunks with source offsets]
    E --> F[Faster-Whisper small CPU INT8]
    E --> G[Optional legacy Whisper CPU]
    E --> H[Opt-in Sarvam English translation]
    F --> I[Timestamped segments + transcript]
    G --> I
    H --> I
    I --> J[Mistral summary and extraction]
    I --> K[MiniLM + per-analysis Chroma + Mistral Q&A]
    I --> L[Save meeting with date and timezone]
    L --> M[Authenticated SQLite memory and evidence facts]
    M --> N[Exact authorized date and meeting scope]
    N --> O[FTS5 + multilingual MiniLM + persistent Chroma]
    O --> P[Cited excerpts and persistent conversations]
```

FFmpeg normalizes **format**, not loudness by default. Optional gain is 0–12 dB;
it can amplify noise or clip peaks, so tune on labeled quiet-speech recordings.
Silero VAD is bundled with Faster-Whisper; it operates on at most a 120-second
window plus two seconds of context by default. Speech intervals are padded and
capped at 25 seconds, with disjoint source-sample ownership. Long continuous
speech or a VAD-window seam can force a cut. These tradeoffs need WER evaluation.

One model serves a bounded number of chunk jobs (`workers`, default 1, max 4).
At most that many inference jobs are submitted at once. Repeated text at different
times is retained; exact duplicate segment intervals are removed. Empty VAD output
does not load ASR or call downstream models. No rejected ASR text is reintroduced
from model-level output.

`core.transcription.transcribe_media` returns segments, transcript, provider,
duration, warnings and stage times. Segment timestamps are seconds relative to
the source audio timeline, including a positive container audio-stream offset.
Sarvam returns only **chunk-level** time ranges. Speakers are `None` until genuine
diarization exists. No absolute meeting dates or user IDs are invented in Phase 1.
Files with unusual discontinuous timestamps still need dedicated validation.

## Transcription-only example

```python
from core.transcription import transcribe_media
from core.transcription_types import TranscriptionConfig

result = transcribe_media("meeting.mp4", TranscriptionConfig(
    model="small", provider="faster-whisper", workers=1, cpu_threads=4,
    language=None,  # language detection; also supports Hindi/Hinglish locally
))
print(result.to_dict())
```

Use `provider="whisper"` for legacy local decoding. Use `provider="sarvam"` with
`allow_external_audio=True` only when you intend to send speech to Sarvam.
Sarvam preserves the legacy saaras:v2.5 English translation endpoint; this changes
output language and must not be compared to Hindi reference WER as transcription.
Its retries cover timeouts, connection errors, HTTP 429 and 5xx; permanent errors
fail immediately. Retries may incur duplicate provider charges after ambiguous
timeouts; no idempotency guarantee is claimed.

For recordings you know contain only English and Hindi, select **English and
Hindi only (experimental)** in Streamlit, enter `en-hi` in the CLI, or use
`TranscriptionConfig.from_env(provider="faster-whisper", language="en-hi")`.
The setting preserves both languages and selects one per decode window. Use
**Hindi** for a recording you know is Hindi throughout and **Automatic** if
other languages may be present. The restriction affects language selection
before decoding.

The text-only `core.transcriber` compatibility functions remain. The old pydub
utilities in `utils/audio_processor.py` are deprecated and are no longer called
by Streamlit or the CLI. Do not use them for bounded processing. The benchmark
contains a documented reproduction of the original algorithm for comparison.

## Data leaving your machine and security limits

- Local ASR keeps audio local; first-use model downloads contact model hosts.
- YouTube acquisition contacts YouTube and its media hosts. Only canonical HTTPS
  video URLs are accepted; playlists/live streams are rejected. Downloads have
  size checks, socket timeouts and bounded retries, not a complete network sandbox.
- Sarvam receives speech audio only after opt-in. No audio is sent to Mistral.
- Mistral receives transcript text for analysis and retrieved excerpts/questions
  for chat. **PII redaction is not implemented.** Avoid sensitive recordings.
- Media is probed, size/duration limited (512 MiB / 2 hours by default), decoded
  with restricted demuxers/protocols and a timeout; temporary files are cleaned up
  on normal success/error. Process termination can leave OS temporary artifacts.
- Meeting memory uses local account sessions and checks ownership before retrieval.
  The Analyse workflow still accepts local paths and has no production upload API.
  Do not expose it publicly. Full adversarial isolation/injection evaluations
  remain pending.
- Escaped output and untrusted-context prompts reduce some risks but do not prove
  injection resistance. Actions/decisions are still free text without evidence
  validation. No isolation or injection acceptance target has been measured.
- VAD and confidence heuristics cannot guarantee rejection of music, noise or
  hallucinations. Overlapping speakers are not separated. Quiet speech can be
  missed; use the threshold/gain controls and evaluate the result.

## Tests and reproducible benchmarks

```sh
python -m benchmarks.check
python -m benchmarks.prepare_datasets
python -m benchmarks.warm_models
python -m benchmarks.run benchmarks/datasets/performance.json --repeats 2 \
  --output benchmarks/results/performance.json
python -m benchmarks.run benchmarks/datasets/accuracy.json --repeats 2 \
  --output benchmarks/results/accuracy.json
python -m benchmarks.run benchmarks/datasets/edge-cases.json --repeats 2 \
  --output benchmarks/results/edge-cases.json
```

If downloads are unavailable, `python -m benchmarks.prepare_datasets
--synthetic-only` builds test fixtures only. They cannot satisfy real-world
performance or quality targets. See [dataset provenance](benchmarks/datasets/README.md).

Both benchmark engines use small multilingual model weights on the same CPU and
the same hashed audio. Baseline reproduces main@5d526a2: whole-file pydub conversion,
ten-minute chunks, original Whisper decoding defaults. Optimized uses Silero VAD,
INT8, beam size 5, and no previous-text conditioning. These decoding differences
are intentional and recorded; quality must be reviewed alongside speed.

Each trial uses a fresh process, with model load included and weights downloaded
before timing. Engine order alternates. Reports record trial wall time, real-time
factor, kernel peak process RSS, sampled process-tree RSS, corpus WER/CER, silence
hallucination rate, hardware, package versions, source SHA/dirty flag, dataset
hashes/settings and failures. Process-tree RSS is a sampled sum, not physical RAM
or PSS. WER/CER normalize Unicode NFC, case, punctuation and whitespace, retaining
Hindi combining marks; raw hypotheses/references remain available for review.

Targets remain **30% less wall time and 25% less peak process RSS** on at least
30 minutes of real audio in repeated trials, with acceptable quality. FLEURS read
speech cannot establish natural meeting/Hinglish accuracy. No target is accepted
solely from unit tests or synthetic fixtures. Measured status is recorded in
[Phase 1 report](docs/PHASE1_RESULTS.md), including any failed runs.

## Measured Phase 1 status

On the 30.18-minute English/Hindi subset (Apple M3, two runs per engine), INT8
used **55.78% less peak process memory**, but was **39.97% slower**. On the separate
20-clip accuracy subset, WER worsened from **36.74% to 39.87%**. The speed and
quality acceptance gates remain open. The complete report includes Hindi/script
issues and a failed noisy-speech fixture; do not treat this branch as production-ready.

To reproduce the separate, single-clip diagnostic after warming model weights:

```sh
python -m benchmarks.profile_inference benchmarks/datasets/performance.json \
  --item-id hi_in-10015817292782645020.wav --compare-language hi
```

This diagnostic does not replace the paired benchmark or establish a quality fix.

## Reproduce Phase 1.1

The repeated 30.18-minute evaluation measured **384.49 seconds** and **800.64 MiB**
median peak process RSS for the opt-in bilingual candidate. This is 20.01% less
time and 57.85% less memory than the original Phase 1 Whisper baseline. Fresh
Whisper measured 461.32 seconds, giving a 16.65% paired runtime reduction.
The 336.46-second stretch goal remains open. The independent accuracy subset
measured 38.41% WER against the original 36.74%, so quality acceptance also remains
open. Both evaluated Hindi runs produced zero Arabic-script characters.

Keep the original Phase 1 datasets and reports in place. Prepare the separate
development split only after the Phase 1 manifests are available. Each row
records staged inference times, memory, language rankings, token IDs and scores.

```sh
python -m benchmarks.prepare_development
python -m benchmarks.phase11 benchmarks/datasets/development.json \
  --output benchmarks/results/phase11-development.json
python -m benchmarks.phase11 benchmarks/datasets/development.json \
  --rows shared-b5 shared-b2 shared-b1 shared-b1-6threads shared-b1-longer batch2-b1 \
  --output benchmarks/results/phase11-development-finalists.json
python -m benchmarks.phase11 benchmarks/datasets/development.json \
  --rows en-hi-b1 en-hi-b1-6threads en-hi-b2 \
  --output benchmarks/results/phase11-development-en-hi.json
python -m benchmarks.check --output benchmarks/results/phase11-tests.json
for set in performance accuracy edge-cases; do
  python -m benchmarks.run "benchmarks/datasets/$set.json" --repeats 2 \
    --candidate benchmarks/phase11_candidate.json \
    --frozen-report "benchmarks/results/phase1-$set.json" \
    --test-report benchmarks/results/phase11-tests.json \
    --output "benchmarks/results/phase11-$set.json"
done
python -m benchmarks.phase11_report
```

Run commands with the model cache configured as shown above. The evaluation
runner verifies the manifest SHA256 and reads each waveform's SHA256 before
timing. The same candidate configuration applies to every evaluation input.

## Remaining roadmap

Phase 2 is implemented as local meeting memory, with measured scope and
limitations documented below. Phase 3: Pydantic evidence validation, PII redaction and separately measured
25-user-isolation / 20-injection tests. Phase 4: retry-safe FastAPI jobs and local
Docker worker, then optional AWS IaC/mocks and an approved deployment benchmark.
Phase 5: full evaluation and a four-bullet resume entry using only verified work.

No AWS resources, deployment, CI pass, quality score or performance improvement
should be inferred from architecture plans or the existence of a test script.


## Persistent meeting memory

Open **Meeting memory** in the Streamlit sidebar. Create a local account, then
save the latest analysis with its actual meeting date/time and timezone. Choose
a meeting, ask date-aware questions or reopen saved conversations. Quotes carry
original media timestamps. Owners/deadlines and decision revisions are stored
through an evidence-entry form that validates the selected transcript excerpt.
Existing free-text extraction remains available in Analyse.

The memory query path runs locally using SQLite FTS5, Chroma and multilingual
MiniLM embeddings. First use may download embedding weights. Set
MEETTRACE_MEMORY_MODEL to a cached model directory for offline use. The default
model is sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.
MEETTRACE_MEMORY_DIR selects the persistent folder and defaults to .meettrace/.
Keep the folder private and out of version control.

The authored functional evaluation passed **50/50 questions**, with **125/125
valid source citations** using real local embeddings. The combined regression
suite passes **96 tests**. Automatic fact extraction and natural multi-meeting
answer accuracy remain unmeasured. Read the [Phase 2 report](docs/PHASE2_RESULTS.md)
for architecture, changed files, setup/demo steps and remaining controls.

Run python -m benchmarks.memory_eval to reproduce the labeled evaluation.
Run python -m benchmarks.check --output benchmarks/results/phase2-tests.json
to reproduce the complete suite while preserving previous reports.

Memory answers use retrieved excerpts and validated fact records. The original
Mistral-based analysis and Q&A remain available. The next phase covers the
security/PII and adversarial evaluation work described in the roadmap.
