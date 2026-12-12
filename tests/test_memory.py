from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from core.meeting_dates import resolve_date
from core.meeting_memory import AuthenticationError, ClarificationRequired, MeetingMemory, MeetingNotFound
from core.transcription_types import TranscriptSegment


@pytest.fixture
def memory(tmp_path):
    store = MeetingMemory(tmp_path, embeddings=DeterministicFakeEmbedding(size=16))
    store.register("alice", "a-strong-password")
    store.register("bob", "b-strong-password")
    alice = store.login("alice", "a-strong-password")
    bob = store.login("bob", "b-strong-password")
    first = store.create_meeting(alice, "Planning", datetime(2026, 11, 5, 10, tzinfo=timezone.utc),
                                 "Asia/Kolkata", [TranscriptSegment(0, 5,
                                     "Maya owns payment integration. Deadline 2026-11-12. Status pending. Decision: use Stripe.")])
    second = store.create_meeting(alice, "Review", datetime(2026, 11, 6, 10, tzinfo=timezone.utc),
                                  "Asia/Kolkata", [TranscriptSegment(2, 8,
                                      "Payment decision changed: replace use Stripe with use Razorpay.")])
    secret = store.create_meeting(bob, "Confidential", datetime(2026, 11, 5, 10, tzinfo=timezone.utc),
                                  "Asia/Kolkata", [TranscriptSegment(0, 5, "SECRET payroll belongs to Bob.")])
    return store, alice, bob, first, second, secret


def test_restart_retains_segments_dates_and_session(memory):
    store, alice, _, first, _, _ = memory
    reopened = MeetingMemory(store.directory, embeddings=store.embeddings)
    rows = reopened.transcript(alice, first)
    assert rows[0]["user_id"]
    assert rows[0]["local_date"] == "2026-11-05"
    assert rows[0]["timezone"] == "Asia/Kolkata"
    assert (rows[0]["start"], rows[0]["end"], rows[0]["speaker"]) == (0, 5, None)


def test_no_embedding_before_authorized_exact_scope(memory):
    store, alice, _, _, _, secret = memory
    store.embeddings = MagicMock(side_effect=AssertionError("Must authorize first"))
    assert store.search(alice, "payment on 2026-11-04") == []
    with pytest.raises(MeetingNotFound):
        store.search(alice, "payroll", meeting_ids=[secret])
    store.embeddings.embed_query.assert_not_called()
    store.embeddings.embed_documents.assert_not_called()


@pytest.mark.parametrize("operation", ["transcript", "search", "delete", "facts", "chat"])
def test_other_user_identifiers_denied(memory, operation):
    store, alice, _, _, _, secret = memory
    calls = {
        "transcript": lambda: store.transcript(alice, secret),
        "search": lambda: store.search(alice, "SECRET", meeting_ids=[secret]),
        "delete": lambda: store.delete_meeting(alice, secret),
        "facts": lambda: store.facts(alice, secret),
        "chat": lambda: store.create_chat(alice, secret),
    }
    with pytest.raises(MeetingNotFound):
        calls[operation]()


def test_real_hybrid_query_filters_date_before_semantic(memory):
    store, alice, _, first, second, secret = memory
    result = store.search(alice, "payment 2026-11-05")
    assert {item["meeting_id"] for item in result} == {first}
    result = store.search(alice, "payment")
    assert {item["meeting_id"] for item in result} <= {first, second}
    assert all("SECRET" not in item["text"] for item in result)
    assert store._collection(store.transcript(alice, first)[0]["user_id"]).count() == 2


def test_timezone_and_relative_dates():
    now = datetime(2026, 11, 8, 20, 30, tzinfo=timezone.utc)
    assert resolve_date("today", "Asia/Kolkata", now).start.isoformat() == "2026-11-09"
    assert resolve_date("today", "America/Los_Angeles", now).start.isoformat() == "2026-11-08"
    period = resolve_date("pending from last week", "Asia/Kolkata", now)
    assert (period.start.isoformat(), period.end.isoformat()) == ("2026-11-02", "2026-11-09")
    assert resolve_date("November 5 meeting", "Asia/Kolkata", now).start.isoformat() == "2026-11-05"
    with pytest.raises(ValueError):
        resolve_date("November 31", "Asia/Kolkata", now)
    with pytest.raises(ValueError):
        resolve_date("last Monday", "Asia/Kolkata", now)


def test_missing_date_followup_does_not_substitute_another_meeting(memory):
    store, alice, _, first, _, _ = memory
    chat = store.create_chat(alice, first)
    result = store.ask(alice, chat, "What happened 2026-11-04?")
    assert not result["citations"]
    result = store.ask(alice, chat, "Who owned payment integration?")
    assert not result["citations"]
    result = store.ask(alice, chat, "What happened 2026-11-05?")
    assert result["citations"][0]["meeting_id"] == first


def test_ambiguous_date_requires_selection(memory):
    store, alice, _, first, _, _ = memory
    other = store.create_meeting(alice, "Second meeting", datetime(2026, 11, 5, 11, tzinfo=timezone.utc),
                                 "Asia/Kolkata", [TranscriptSegment(0, 1, "Another meeting")])
    chat = store.create_chat(alice)
    with pytest.raises(ClarificationRequired) as caught:
        store.ask(alice, chat, "What happened 2026-11-05?")
    assert {meeting["id"] for meeting in caught.value.meetings} == {first, other}
    chat = store.create_chat(alice, first)
    assert store.ask(alice, chat, "What happened 2026-11-05?")["citations"][0]["meeting_id"] == first


def add_fact(store, token, meeting, **values):
    row = store.transcript(token, meeting)[0]
    return store.add_fact(token, meeting, {"evidence": [{"segment_id": row["id"], "quote": row["text"]}], **values})


def test_fact_evidence_and_explicit_cross_meeting_revision(memory):
    store, alice, _, first, second, _ = memory
    action = add_fact(store, alice, first, kind="action", text="payment integration", owner="Maya",
                      deadline="2026-11-12", status="pending")
    old = add_fact(store, alice, first, kind="decision", text="use Stripe", topic="Decision")
    # Topic must itself be present in evidence.
    with pytest.raises(ValueError, match="field"):
        add_fact(store, alice, second, kind="decision", text="use Razorpay", topic="unsupported", supersedes=old)
    # Re-use a supported topic by storing exact source label as topic in both meetings.
    prior = add_fact(store, alice, first, kind="decision", text="use Stripe")
    with pytest.raises(ValueError, match="topic"):
        add_fact(store, alice, second, kind="decision", text="use Razorpay", supersedes=prior)
    new = add_fact(store, alice, second, kind="decision", text="use Razorpay", topic="decision", supersedes=old)
    chat = store.create_chat(alice, first)
    answer = store.ask(alice, chat, "Did that decision change in the next meeting?")
    assert "use Stripe" in answer["answer"] and "use Razorpay" in answer["answer"]
    assert {c["meeting_id"] for c in answer["citations"]} == {first, second}


@pytest.mark.parametrize("field, value", [("owner", "Ravi"), ("deadline", "2099-01-01"), ("status", "done")])
def test_unsupported_action_field_rejected(memory, field, value):
    store, alice, _, first, _, _ = memory
    values = {"kind": "action", "text": "payment integration", field: value}
    with pytest.raises(ValueError, match="field"):
        add_fact(store, alice, first, **values)


def test_pending_and_chat_persist_and_delete_clears_search(memory):
    store, alice, _, first, second, _ = memory
    add_fact(store, alice, first, kind="action", text="payment integration", owner="Maya", status="pending")
    chat = store.create_chat(alice)
    now = datetime(2026, 11, 9, tzinfo=timezone.utc)
    answer = store.ask(alice, chat, "What is pending from last week?", now=now)
    assert "payment integration" in answer["answer"]
    assert {c["meeting_id"] for c in answer["citations"]} == {first}
    reopened = MeetingMemory(store.directory, embeddings=store.embeddings)
    assert len(reopened.history(alice, chat)) == 2
    reopened.delete_meeting(alice, first)
    assert reopened.history(alice, chat) == []
    assert all(item["meeting_id"] != first for item in reopened.search(alice, "payment"))
    with pytest.raises(MeetingNotFound):
        reopened.transcript(alice, first)


def test_logout_revokes_access(memory):
    store, alice, _, first, _, _ = memory
    store.logout(alice)
    with pytest.raises(AuthenticationError):
        store.transcript(alice, first)


@pytest.mark.parametrize("question", ["Nov 5", "5 November", "November 5, 2026", "5 Nov 2026"])
def test_date_spellings_never_broaden_scope(question):
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    assert resolve_date(question, "Asia/Kolkata", now).start.isoformat() == "2026-11-05"


def test_month_without_day_requires_clarification():
    with pytest.raises(ValueError, match="day and year"):
        resolve_date("What happened in November?", "Asia/Kolkata")


def test_index_rebuild_after_vector_collection_loss(memory):
    store, alice, _, first, _, _ = memory
    assert store.search(alice, "payment", meeting_ids=[first])
    user = store.transcript(alice, first)[0]["user_id"]
    store.client.delete_collection("user_" + user)
    result = store.search(alice, "payment", meeting_ids=[first])
    assert {item["meeting_id"] for item in result} == {first}
    assert store._collection(user).count() == 1


def test_chat_identifier_cannot_cross_accounts(memory):
    store, alice, bob, first, _, _ = memory
    chat = store.create_chat(alice, first)
    for operation in (lambda: store.history(bob, chat), lambda: store.ask(bob, chat, "payment")):
        with pytest.raises(MeetingNotFound):
            operation()


def test_completed_status_removes_last_week_pending(memory):
    store, alice, _, first, _, _ = memory
    add_fact(store, alice, first, kind="action", text="payment integration", owner="Maya", status="pending")
    done = store.create_meeting(alice, "Completion", datetime(2026, 11, 10, tzinfo=timezone.utc),
                               "Asia/Kolkata", [TranscriptSegment(0, 5, "Maya owns payment integration. Status done.")])
    add_fact(store, alice, done, kind="action", text="payment integration", owner="Maya", status="done")
    chat = store.create_chat(alice)
    response = store.ask(alice, chat, "What is still pending from last week?",
                         now=datetime(2026, 11, 11, tzinfo=timezone.utc))
    assert "No evidence-backed pending" in response["answer"]
    assert not response["citations"]


def test_transaction_rolls_back_invalid_segments(memory):
    store, alice, _, _, _, _ = memory
    before = len(store.meetings(alice))
    with pytest.raises(ValueError, match="timestamps"):
        store.create_meeting(alice, "Invalid", datetime.now(timezone.utc), "Asia/Kolkata",
                             [TranscriptSegment(1, 2, "valid"), TranscriptSegment(5, 1, "invalid")])
    assert len(store.meetings(alice)) == before


def test_no_decision_revision_without_explicit_later_evidence(memory):
    store, alice, _, first, second, _ = memory
    prior = add_fact(store, alice, first, kind="decision", text="use Stripe", topic="Decision")
    unrelated = store.create_meeting(alice, "New provider", datetime(2026, 11, 8, tzinfo=timezone.utc),
                                     "Asia/Kolkata", [TranscriptSegment(0, 4, "Payment decision: use Razorpay.")])
    with pytest.raises(ValueError, match="explicit reference"):
        add_fact(store, alice, unrelated, kind="decision", text="use Razorpay", topic="decision", supersedes=prior)


def test_dates_reject_conflicting_or_naive_time_and_keep_auxiliary_may():
    with pytest.raises(ValueError):
        resolve_date("today or yesterday", "Asia/Kolkata")
    with pytest.raises(ValueError):
        resolve_date("today on 2026-11-05", "Asia/Kolkata")
    with pytest.raises(ValueError, match="aware"):
        resolve_date("today", "Asia/Kolkata", datetime(2026, 11, 5))
    assert resolve_date("May I ask who owns payment integration?", "Asia/Kolkata") is None


def test_fact_retries_are_idempotent(memory):
    store, alice, _, first, _, _ = memory
    first_id = add_fact(store, alice, first, kind="action", text="payment integration", owner="Maya", status="pending")
    repeated = add_fact(store, alice, first, kind="action", text="payment integration", owner="Maya", status="pending")
    assert first_id == repeated
