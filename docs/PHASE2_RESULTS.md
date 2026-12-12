# Phase 2 — persistent meeting memory

Implemented after the Phase 1.1 evaluation on the existing feature branch.
The Phase 1.1 stretch-speed and original-Whisper quality targets remain open.
This phase adds local meeting memory independently of those inference targets.

## Implemented behavior

- SQLite stores account records, hashed sessions, meeting metadata, source
  segments, evidence-backed actions/decisions and chat history. Segments retain
  their speaker and source-relative start/end. Their meeting relationship
  supplies the authenticated user, meeting date, timezone and UTC meeting start.
- Local passwords use salted scrypt. Only session-token hashes are stored.
  Sessions expire after 12 hours and sign-out revokes access. Streamlit sign-out
  also clears the previous analysis from the browser session.
- FTS5 lexical ranking and local multilingual MiniLM embeddings in persistent
  Chroma are merged using reciprocal-rank fusion. SQLite resolves authorized
  meeting IDs and exact date ranges before embedding/index queries. Chroma uses
  a separate collection per account and matching metadata filters. Returned IDs
  are rechecked against live SQLite ownership and existence.
- ISO dates, month/day forms and today/yesterday/this week/last week are supported.
  Relative dates use the supplied IANA timezone. A yearless named date uses the
  current local year. Missing dates retain an empty chat scope for follow-ups.
  Ambiguous dates require selection; unsupported weekday/month-only queries
  request clarification.
- Pydantic fact records require exact transcript quotations for stored fields.
  A decision revision requires a matching explicit topic, a prior authorized
  decision from an earlier meeting and a later quote referencing the previous
  text with an explicit change cue. Both discussions are cited.
- Pending tasks use explicit pending/done evidence, matching exact task and owner
  text case-insensitively. Later completed statuses remove an earlier pending
  item, including a task originating last week.
- Chat scope and quoted answers survive restarts. Deleted meetings lose SQLite
  segments, facts, FTS rows and meeting chats. Other chat histories citing the
  meeting are cleared. Vector deletion is retriable through cleanup_vectors(token).
  Missing vectors are rebuilt on the next authorized search.

## Measured validation

The combined suite passes **96 tests with zero failures**, preserving all 66
checks from Phase 1.1. Tests include actual SQLite/FTS5 and Chroma behavior,
timezone boundaries, date clarification, empty-date follow-ups, cross-account
identifiers, session revocation, fact evidence, explicit decision changes, index
recovery, transaction rollback, pending-state changes and the Streamlit
login/save/question/sign-out path.

One existing LangChain embedding-wrapper deprecation warning remains.
Hosted GitHub Actions execution has not been verified in this chat.
Python source also parses under Python 3.10–3.12 grammar; executed tests used
Python 3.11.15. Both earlier inference-report sets and their original waveforms
passed the final SHA256 integrity check.

The authored evaluation answered **50 of 50 labeled questions** under its
extractive answer criteria. All **125 returned citations** matched their
original segment IDs, meeting IDs, quotes, dates, timezone and timestamps.
The answer target is met on this corpus. Citation validity was measured
separately as **125/125**.

The evaluation used real local
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 embeddings and
persistent Chroma in a temporary directory. Six meeting transcripts and
annotated facts are authored fixtures. Facts were loaded through the same
evidence-validation API used by the app. Questions test retrieved excerpts,
pending state and explicit decision changes. Automatic fact extraction,
open-ended LLM generation, natural multi-meeting and Hindi retrieval accuracy
remain unmeasured.

- Backend evaluation source commit f86d04edbbf23767aa544361e8cb4392599dd8b6.
- Final UI and dependency commit 50cfd6e.
- Reports: benchmarks/results/phase2-memory.json and phase2-tests.json.
- Corpus and labels: benchmarks/memory/corpus.json and questions.json.
- Reproduce with python -m benchmarks.memory_eval after caching embedding weights.
  Set MEETTRACE_MEMORY_MODEL to a cached model directory for offline use.

## Use in Streamlit

1. Run streamlit run app.py and analyse a recording using the existing workflow.
2. Open **Meeting memory**, create a local account and sign in.
3. Expand **Save latest analysis**. Enter the actual meeting start with UTC
   offset, timezone and title, then save.
4. Select a meeting or search all meetings. Ask a date question or reopen a saved
   conversation. Answers quote sources with original media timestamps.
5. To store an action or decision, enter its exact wording and select the
   supporting transcript excerpt. Owners, deadlines and statuses are optional
   and are rejected when the chosen excerpt lacks their wording.
6. For a decision revision, select the earlier decision and provide the later
   transcript statement and topic. Ask about the next meeting from the earlier
   meeting's conversation to see both sources.

The original summary/extraction/RAG workflow remains available under **Analyse**.
Free-text extracted actions and decisions are not automatically promoted into
persistent facts. Persistent facts require the evidence-entry form or add_fact
API. Automatic evidence-aligned extraction remains further work.

## Files and architecture

- core/meeting_memory.py implements account/session checks, SQLite persistence,
  Chroma/FTS retrieval, evidence validation, chat scope, revisions and deletion.
- core/meeting_dates.py resolves supported date expressions.
- core/meeting_evidence.py defines strict action/decision/evidence models.
- pages_meeting_memory.py supplies the Streamlit memory workflow; app.py selects
  it from the sidebar.
- tests/test_memory.py and test_memory_ui.py cover the new behavior.
- Dependency manifests explicitly include Pydantic. Default data directory
  .meettrace/ is excluded from Git.

SQLite remains authoritative if vector indexing is interrupted. The vector index
contains embeddings and meeting/account identifiers. Transcript text is loaded
from authorized SQLite rows after retrieval. Upserts use stable segment IDs.

## Remaining limitations and priority

The validator checks exact quotations and field wording. It does not prove
semantic entailment or detect every negation/misleading attribution. Revision
cues currently cover English. Renamed/reassigned tasks require review because
state matching uses task/owner text. Extractive answers may include irrelevant
retrieved excerpts and are labeled as transcript excerpts.

The local database is not encrypted at rest. Local path input remains unsuitable
for a public upload boundary. Password rate limiting, PII redaction, the full
25-case isolation evaluation and 20-case injection evaluation remain Phase 3 work.
Deletion removes logical storage/index records, without forensic secure-erasure
or backup-removal guarantees.

The next priority is Phase 3 evidence entailment/PII controls and separate
adversarial evaluations. AWS, asynchronous jobs and cloud acceptance benchmarks
remain later work. No AWS resources were deployed.
