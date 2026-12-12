"""Run 50 labeled extractive multi-meeting questions with real local embeddings and Chroma."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import platform
import importlib.metadata
import tempfile
import time

from benchmarks.run import ROOT, cpu_model, file_hash
from core.meeting_memory import MeetingMemory
from core.transcription_types import TranscriptSegment


def seed(store):
    corpus = json.loads((ROOT / "benchmarks/memory/corpus.json").read_text())
    store.register("evaluate", "local-evaluation-password")
    token = store.login("evaluate", "local-evaluation-password")
    meetings, facts, sources = {}, {}, {}
    for meeting in corpus["meetings"]:
        segments = [TranscriptSegment(segment["start"], segment["end"], segment["text"], segment["speaker"])
                    for segment in meeting["segments"]]
        meeting_id = store.create_meeting(token, meeting["title"], datetime.fromisoformat(meeting["starts"]),
                                          meeting["timezone"], segments)
        meetings[meeting["key"]] = meeting_id
        rows = store.transcript(token, meeting_id)
        by_key = {segment["key"]: row for segment, row in zip(meeting["segments"], rows, strict=True)}
        sources.update({row["id"]: row for row in rows})
        for authored in meeting["facts"]:
            value = {key: field for key, field in authored.items()
                     if key not in {"key", "evidence_key", "supersedes_key"}}
            row = by_key[authored["evidence_key"]]
            value["evidence"] = [{"segment_id": row["id"], "quote": row["text"]}]
            if authored.get("supersedes_key"):
                value["supersedes"] = facts[authored["supersedes_key"]]
            facts[authored["key"]] = store.add_fact(token, meeting_id, value)
    return token, meetings, sources


def evaluate():
    questions_path = ROOT / "benchmarks/memory/questions.json"
    questions = json.loads(questions_path.read_text())
    if len(questions) != 50:
        raise ValueError("Expected 50 labeled questions")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="meettrace-memory-eval-") as directory:
        store = MeetingMemory(directory)
        token, meetings, sources = seed(store)
        questions_results = []
        correct_citations = 0
        all_citations = 0
        for index, case in enumerate(questions):
            chat_id = store.create_chat(token, meetings.get(case.get("selected")))
            response = store.ask(token, chat_id, case["question"],
                                 now=datetime.fromisoformat(case.get("now", "2026-11-23T12:00:00+05:30")))
            text = response["answer"].casefold()
            correct = all(part.casefold() in text for part in case["contains"])
            correct = correct and not any(part.casefold() in text for part in case.get("exclude", []))
            scope = {meetings[key] for key in case["scope"]} if "scope" in case else None
            actual = {citation["meeting_id"] for citation in response["citations"]}
            if scope is not None:
                correct = correct and actual == scope
            citation_checks = []
            for citation in response["citations"]:
                row = sources.get(citation["id"])
                valid = bool(row) and all(row[key] == citation[key] for key in
                                           ("meeting_id", "start", "end", "text", "local_date", "timezone"))
                valid = valid and (scope is None or citation["meeting_id"] in scope)
                correct_citations += valid
                all_citations += 1
                citation_checks.append(valid)
            questions_results.append({"case": index+1, "labels": case, "response": response,
                                      "correct": correct, "valid_citations": citation_checks})
            print(f"Question {index+1}: {'pass' if correct else 'FAIL'}", flush=True)
        passed = sum(row["correct"] for row in questions_results)
        report = {"kind": "authored extractive functional evaluation", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "cpu": cpu_model(), "embedding_model": os.getenv("MEETTRACE_MEMORY_MODEL",
                      "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
                  "platform": platform.platform(),
                  "packages": {name: importlib.metadata.version(name) for name in
                               ("chromadb", "sentence-transformers", "pydantic", "torch")},
                  "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in
                                    [*ROOT.glob("core/meeting*.py"), Path(__file__).resolve()]},
                  "corpus_sha256": file_hash(ROOT / "benchmarks/memory/corpus.json"),
                  "questions_sha256": file_hash(questions_path), "questions": 50,
                  "correct_answers": passed, "failures": 50-passed, "answer_target_met": passed >= 45,
                  "citation_count": all_citations, "valid_citations": correct_citations,
                  "citation_validity": correct_citations / all_citations if all_citations else None,
                  "wall_seconds": time.perf_counter()-started, "results": questions_results,
                  "limitations": ["Authored synthetic meetings and labels, with extractor-independent annotated facts.",
                                  "Extractive response mode; free-form LLM answer accuracy is unmeasured.",
                                  "No natural multi-meeting or Hindi retrieval evaluation was performed."]}
        output = ROOT / "benchmarks/results/phase2-memory.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print({key: report[key] for key in ("correct_answers", "failures", "citation_validity")})
        return passed


if __name__ == "__main__":
    evaluate()
