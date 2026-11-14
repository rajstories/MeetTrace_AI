# Dataset manifests

Run `python -m benchmarks.prepare_datasets` from the repository root. It streams
at least 15 minutes each of English (`en_us`) and Hindi (`hi_in`) FLEURS test audio
at revision `86d16aee3bf3cff25a23a354882b8e36a721f9b1`, writes source checksums and
references, and creates three manifests:

- `performance.json`: two concatenated read-speech sequences, at least 30 minutes
  total, source clip provenance included. Natural recording silences are retained.
- `accuracy.json`: 10 original clips per language with publisher reference text.
- `edge-cases.json`: synthetic silence, noise, tones; transformed quiet/noisy speech,
  long pauses and an explicitly constructed English→Hindi switch.

Source: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0;
cite FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech
(Conneau et al., 2022). Retain this attribution when sharing derived material.

The source has multiple voices, but the TSV has no speaker identifiers: do not
claim verified speaker counts, accent coverage, realistic meeting noise or natural
Hinglish coverage. References are publisher annotations, not manually verified here.
Do not equate reading accuracy with meeting accuracy. Source clips overlap between
performance and accuracy sets; neither is a training set.

Downloads/audio and generated manifests are ignored by Git. If downloads fail,
`--synthetic-only` creates only pipeline fixtures, never a qualifying performance
dataset. Custom manifests can use the same schema, relative audio paths and SHA256.
