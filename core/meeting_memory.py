"""Local authenticated meeting memory. SQLite is authoritative for every disclosure."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
import uuid
from zoneinfo import ZoneInfo

from core.meeting_dates import resolve_date
from core.meeting_evidence import MeetingFact


class AuthenticationError(ValueError):
    pass


class MeetingNotFound(ValueError):
    pass


class ClarificationRequired(ValueError):
    def __init__(self, meetings):
        super().__init__("Multiple meetings match. Select a meeting before continuing.")
        self.meetings = meetings


def identifier():
    return uuid.uuid4().hex


def utc(value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Meeting times require an explicit timezone")
    return value.astimezone(timezone.utc).isoformat()


def password_hash(password, salt):
    if not 10 <= len(password) <= 256:
        raise ValueError("Passwords must contain 10–256 characters")
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1).hex()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
 id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, password_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
 token_hash TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS meetings(
 id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), title TEXT NOT NULL,
 starts_utc TEXT NOT NULL, timezone TEXT NOT NULL, local_date TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS meeting_scope ON meetings(user_id, starts_utc);
CREATE TABLE IF NOT EXISTS segments(
 id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
 start REAL NOT NULL CHECK(start>=0), end REAL NOT NULL CHECK(end>start), speaker TEXT,
 text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS segment_meeting ON segments(meeting_id);
CREATE VIRTUAL TABLE IF NOT EXISTS segment_fts USING fts5(
 segment_id UNINDEXED, text, tokenize='unicode61');
CREATE TRIGGER IF NOT EXISTS segment_fts_insert AFTER INSERT ON segments BEGIN
 INSERT INTO segment_fts(segment_id,text) VALUES(new.id,new.text); END;
CREATE TRIGGER IF NOT EXISTS segment_fts_delete AFTER DELETE ON segments BEGIN
 DELETE FROM segment_fts WHERE segment_id=old.id; END;
CREATE TABLE IF NOT EXISTS facts(
 id TEXT PRIMARY KEY, meeting_id TEXT REFERENCES meetings(id) ON DELETE CASCADE, payload TEXT NOT NULL,
 supersedes TEXT REFERENCES facts(id) ON DELETE SET NULL);
CREATE TABLE IF NOT EXISTS chats(
 id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id), meeting_id TEXT REFERENCES meetings(id) ON DELETE CASCADE,
 scope TEXT NOT NULL DEFAULT 'null');
CREATE TABLE IF NOT EXISTS messages(
 id INTEGER PRIMARY KEY, chat_id TEXT REFERENCES chats(id) ON DELETE CASCADE,
 role TEXT NOT NULL, text TEXT NOT NULL, citations TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vector_deletions(user_id TEXT NOT NULL, segment_id TEXT PRIMARY KEY);
PRAGMA user_version=2;
"""


class MeetingMemory:
    def __init__(self, directory, embeddings=None):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.directory / "meetings.sqlite3"
        self.embeddings = embeddings
        self.lock = threading.RLock()
        self.client = None
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > 2:
                raise ValueError("This meeting database requires a newer application version")
            if version == 1:
                db.execute("ALTER TABLE chats ADD COLUMN scope TEXT NOT NULL DEFAULT 'null'")
            db.executescript(SCHEMA)
        os.chmod(self.path, 0o600)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, username, password):
        username = username.strip().casefold()
        if not re.fullmatch(r"[a-z0-9_.-]{3,64}", username):
            raise ValueError("Use 3–64 letters, numbers, underscores, periods or dashes")
        salt = secrets.token_bytes(16)
        digest = password_hash(password, salt)
        with self.connect() as db:
            try:
                db.execute("INSERT INTO users VALUES(?,?,?,?)", (identifier(), username, salt, digest))
            except sqlite3.IntegrityError as error:
                raise ValueError("Username is unavailable") from error

    def login(self, username, password):
        with self.connect() as db:
            row = db.execute("SELECT * FROM users WHERE username=?", (username.strip().casefold(),)).fetchone()
            salt = row["salt"] if row else bytes(16)
            try:
                digest = password_hash(password, salt)
            except ValueError as error:
                raise AuthenticationError("Invalid credentials") from error
            if row is None or not hmac.compare_digest(digest, row["password_hash"]):
                raise AuthenticationError("Invalid credentials")
            token = secrets.token_urlsafe(32)
            db.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES(?,?,?)",
                       (hashlib.sha256(token.encode()).hexdigest(), row["id"], time.time() + 12*3600))
        return token

    def _user(self, db, token):
        digest = hashlib.sha256(str(token).encode()).hexdigest()
        row = db.execute("SELECT user_id FROM sessions WHERE token_hash=? AND expires>?",
                         (digest, time.time())).fetchone()
        if row is None:
            raise AuthenticationError("Sign in to access meeting memory")
        return row["user_id"]

    def logout(self, token):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(str(token).encode()).hexdigest(),))

    def _meeting(self, db, user, meeting_id):
        row = db.execute("SELECT * FROM meetings WHERE id=? AND user_id=?", (meeting_id, user)).fetchone()
        if row is None:
            raise MeetingNotFound("Meeting unavailable")
        return dict(row)

    def create_meeting(self, token, title, starts, zone, segments):
        ZoneInfo(zone)
        if not title.strip() or len(title) > 200:
            raise ValueError("A meeting title of at most 200 characters is required")
        timestamp = utc(starts)
        local_date = starts.astimezone(ZoneInfo(zone)).date().isoformat()
        meeting_id = identifier()
        with self.connect() as db:
            user = self._user(db, token)
            db.execute("INSERT INTO meetings VALUES(?,?,?,?,?,?)",
                       (meeting_id, user, title.strip(), timestamp, zone, local_date))
            for segment in segments:
                # Reuse the timestamped transcription representation, validate before storing.
                if not all(math.isfinite(t) for t in (segment.start, segment.end)) or not 0 <= segment.start < segment.end:
                    raise ValueError("Invalid source timestamps")
                if not segment.text.strip():
                    raise ValueError("Transcript segments must contain text")
                db.execute("INSERT INTO segments(id,meeting_id,start,end,speaker,text) VALUES(?,?,?,?,?,?)",
                           (identifier(), meeting_id, segment.start, segment.end, segment.speaker, segment.text))
        return meeting_id

    def meetings(self, token, question="", zone="Asia/Kolkata", now=None):
        dates = resolve_date(question, zone, now)
        with self.connect() as db:
            user = self._user(db, token)
            sql, params = "SELECT * FROM meetings WHERE user_id=?", [user]
            if dates:
                start, end = dates.utc_bounds(zone)
                sql += " AND starts_utc>=? AND starts_utc<?"
                params.extend((start, end))
            return [dict(row) for row in db.execute(sql + " ORDER BY starts_utc,id", params)]

    def transcript(self, token, meeting_id):
        with self.connect() as db:
            user = self._user(db, token)
            self._meeting(db, user, meeting_id)
            return [dict(row) for row in db.execute(
                "SELECT s.*,m.user_id,m.local_date,m.timezone,m.starts_utc FROM segments s "
                "JOIN meetings m ON m.id=s.meeting_id WHERE m.user_id=? AND m.id=? ORDER BY s.start,s.id",
                (user, meeting_id))]

    def add_fact(self, token, meeting_id, value):
        fact = MeetingFact.model_validate(value)
        with self.connect() as db:
            user = self._user(db, token)
            meeting = self._meeting(db, user, meeting_id)
            quotes = []
            for evidence in fact.evidence:
                row = db.execute("SELECT text FROM segments WHERE id=? AND meeting_id=?",
                                 (evidence.segment_id, meeting_id)).fetchone()
                if row is None or evidence.quote not in row["text"]:
                    raise ValueError("Fact evidence must quote an exact segment from this meeting")
                quotes.append(evidence.quote)
            for field in (fact.text, fact.owner, fact.deadline, fact.status, fact.topic):
                if field is not None and (not field.strip() or not any(
                        re.search(r"(?<!\w)" + re.escape(field) + r"(?!\w)", quote, re.I) for quote in quotes)):
                    raise ValueError("Each fact field requires supporting transcript evidence")
            if fact.kind == "decision" and any(value is not None for value in (fact.owner, fact.deadline, fact.status)):
                raise ValueError("Owner, deadline and status belong to action items")
            if fact.kind == "action" and fact.supersedes:
                raise ValueError("Decision revisions require decision facts")
            if fact.kind == "action":
                existing = db.execute("SELECT payload FROM facts WHERE meeting_id=?", (meeting_id,)).fetchall()
                for stored in existing:
                    prior_action = MeetingFact.model_validate_json(stored["payload"])
                    if (prior_action.kind == "action" and prior_action.text.casefold() == fact.text.casefold()
                            and (prior_action.owner or "").casefold() == (fact.owner or "").casefold()
                            and prior_action.status != fact.status):
                        raise ValueError("Conflicting action statuses in the same meeting require review")
            if fact.supersedes:
                previous = db.execute(
                    "SELECT f.*,m.starts_utc FROM facts f JOIN meetings m ON m.id=f.meeting_id "
                    "WHERE f.id=? AND m.user_id=?", (fact.supersedes, user)).fetchone()
                if previous is None or previous["starts_utc"] >= meeting["starts_utc"]:
                    raise ValueError("The prior decision must belong to an earlier authorized meeting")
                old = MeetingFact.model_validate_json(previous["payload"])
                if old.kind != "decision" or not fact.topic or not old.topic or old.topic.casefold() != fact.topic.casefold():
                    raise ValueError("Decision revisions must share an explicit topic")
                if not any(old.text.casefold() in q.casefold()
                           and re.search(r"\b(change|changed|replace|replaced|instead|reverse|reversed)\b", q, re.I)
                           for q in quotes):
                    raise ValueError("A revision needs an explicit reference to the earlier decision and a change")
            fact_id = identifier()
            duplicate = db.execute("SELECT id FROM facts WHERE meeting_id=? AND payload=?",
                                   (meeting_id, fact.model_dump_json())).fetchone()
            if duplicate:
                return duplicate["id"]
            db.execute("INSERT INTO facts VALUES(?,?,?,?)",
                       (fact_id, meeting_id, fact.model_dump_json(), fact.supersedes))
            return fact_id

    def facts(self, token, meeting_id=None, kind=None):
        with self.connect() as db:
            user = self._user(db, token)
            if meeting_id:
                self._meeting(db, user, meeting_id)
            rows = db.execute(
                "SELECT f.*,m.starts_utc FROM facts f JOIN meetings m ON m.id=f.meeting_id "
                "WHERE m.user_id=? ORDER BY m.starts_utc,f.id", (user,)).fetchall()
            return [dict(row) | {"value": json.loads(row["payload"])} for row in rows
                    if (not meeting_id or row["meeting_id"] == meeting_id)
                    and (not kind or json.loads(row["payload"])["kind"] == kind)]

    def _collection(self, user):
        if self.client is None:
            import chromadb
            from chromadb.config import Settings
            self.client = chromadb.PersistentClient(
                path=str(self.directory / "vectors"), settings=Settings(anonymized_telemetry=False))
        return self.client.get_or_create_collection("user_" + user, embedding_function=None)

    def _embedding(self):
        if self.embeddings is None:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=os.getenv("MEETTRACE_MEMORY_MODEL",
                                     "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True})
        return self.embeddings

    def search(self, token, question, *, meeting_ids=None, zone="Asia/Kolkata", now=None, limit=6):
        if not question.strip() or len(question) > 4000 or not 1 <= limit <= 20:
            raise ValueError("Provide a question and a result limit between 1 and 20")
        # Resolve exact authorized IDs in SQLite before creating an embedding or vector query.
        eligible = self.meetings(token, question, zone, now)
        if meeting_ids is not None:
            requested = set(meeting_ids)
            all_owned = {meeting["id"] for meeting in self.meetings(token)}
            if not requested <= all_owned:
                raise MeetingNotFound("Meeting unavailable")
            eligible = [meeting for meeting in eligible if meeting["id"] in requested]
        ids = [meeting["id"] for meeting in eligible]
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        with self.lock, self.connect() as db:
            user = self._user(db, token)
            rows = db.execute(
                f"SELECT s.*,m.user_id,m.local_date,m.timezone,m.starts_utc,m.title FROM segments s "
                f"JOIN meetings m ON m.id=s.meeting_id WHERE m.user_id=? AND m.id IN ({marks})",
                [user, *ids]).fetchall()
            if not rows:
                return []
            collection = self._collection(user)
            present = set(collection.get(ids=[row["id"] for row in rows], include=[])["ids"])
            pending = [row for row in rows if row["id"] not in present]
            embedding = self._embedding()
            for start in range(0, len(pending), 32):
                batch = pending[start:start+32]
                collection.upsert(
                    ids=[row["id"] for row in batch],
                    embeddings=embedding.embed_documents([row["text"] for row in batch]),
                    metadatas=[{"meeting_id": row["meeting_id"], "user_id": user} for row in batch])
            # Both collection and metadata enforce tenant scope. Exact date/meeting eligibility is fixed above.
            semantic = collection.query(
                query_embeddings=[embedding.embed_query(question)], n_results=min(len(rows), 20),
                where={"$and": [{"user_id": user}, {"meeting_id": {"$in": ids}}]},
                include=["distances"])["ids"][0]
            words = re.findall(r"\w+", question, re.UNICODE)[:40]
            lexical = []
            if words:
                expression = " OR ".join('"' + word + '"' for word in words)
                lexical = [row[0] for row in db.execute(
                    f"SELECT s.id FROM segment_fts JOIN segments s ON s.id=segment_fts.segment_id "
                    f"JOIN meetings m ON m.id=s.meeting_id WHERE segment_fts MATCH ? AND m.user_id=? "
                    f"AND m.id IN ({marks}) ORDER BY bm25(segment_fts) LIMIT 20",
                    [expression, user, *ids])]
            scores = {}
            for ranking in (lexical, semantic):
                for rank, segment_id in enumerate(ranking):
                    scores[segment_id] = scores.get(segment_id, 0) + 1 / (60 + rank)
        # Recheck live authorization and existence after index work, so a deletion cannot resurrect a result.
        with self.connect() as db:
            user = self._user(db, token)
            valid = {row["id"]: dict(row) for row in db.execute(
                f"SELECT s.*,m.user_id,m.local_date,m.timezone,m.starts_utc,m.title FROM segments s "
                f"JOIN meetings m ON m.id=s.meeting_id WHERE m.user_id=? AND m.id IN ({marks})", [user, *ids])}
        return [valid[key] for key in sorted(scores, key=lambda key: (-scores[key], key)) if key in valid][:limit]

    def create_chat(self, token, meeting_id=None):
        with self.connect() as db:
            user = self._user(db, token)
            if meeting_id:
                self._meeting(db, user, meeting_id)
            chat_id = identifier()
            db.execute("INSERT INTO chats VALUES(?,?,?,?)",
                       (chat_id, user, meeting_id, json.dumps([meeting_id] if meeting_id else None)))
            return chat_id

    def chats(self, token):
        with self.connect() as db:
            user = self._user(db, token)
            return [dict(row) for row in db.execute(
                "SELECT c.id,c.meeting_id,m.title,COUNT(msg.id) AS message_count FROM chats c "
                "LEFT JOIN meetings m ON m.id=c.meeting_id LEFT JOIN messages msg ON msg.chat_id=c.id "
                "WHERE c.user_id=? GROUP BY c.id ORDER BY c.rowid DESC", (user,))]

    def _chat(self, db, user, chat_id):
        row = db.execute("SELECT * FROM chats WHERE id=? AND user_id=?", (chat_id, user)).fetchone()
        if row is None:
            raise MeetingNotFound("Chat unavailable")
        return row

    def history(self, token, chat_id):
        with self.connect() as db:
            user = self._user(db, token)
            self._chat(db, user, chat_id)
            return [dict(row) | {"citations": json.loads(row["citations"])} for row in
                    db.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,))]

    def ask(self, token, chat_id, question, zone="Asia/Kolkata", now=None):
        with self.connect() as db:
            user = self._user(db, token)
            chat = self._chat(db, user, chat_id)
            selected = chat["meeting_id"]
            stored_scope = json.loads(chat["scope"])
        dates = resolve_date(question, zone, now)
        meetings = self.meetings(token, question, zone, now) if dates else self.meetings(token)
        if dates and dates.end.toordinal() - dates.start.toordinal() == 1 and len(meetings) > 1:
            matched = [meeting for meeting in meetings if meeting["id"] == selected]
            if not matched:
                raise ClarificationRequired(meetings)
            meetings = matched
        if dates:
            ids = [meeting["id"] for meeting in meetings]
        else:
            ids = stored_scope if stored_scope is not None else [meeting["id"] for meeting in meetings]
        # Following an exact date remembers that meeting, while a missing date yields an explicit empty scope.
        if dates and len(ids) == 1:
            selected = ids[0]
        if "next meeting" in question.casefold():
            if not selected:
                raise ValueError("Select the earlier meeting before asking about the next meeting")
            all_meetings = self.meetings(token)
            previous = next((meeting for meeting in all_meetings if meeting["id"] == selected), None)
            if previous is None:
                raise MeetingNotFound("Meeting unavailable")
            later = [meeting for meeting in all_meetings if meeting["starts_utc"] > previous["starts_utc"]]
            if later:
                tied = [meeting for meeting in later if meeting["starts_utc"] == later[0]["starts_utc"]]
                if len(tied) > 1:
                    raise ClarificationRequired(tied)
            ids = [selected] + ([later[0]["id"]] if later else [])
            return self._answer_changes(token, chat_id, question, ids, selected)
        rows = self.search(token, question, meeting_ids=ids, zone=zone, now=now)
        text = "Transcript excerpts:\n" + "\n".join(row["text"] for row in rows) if rows else "No supporting evidence was found in the selected meetings."
        citations = [self._citation(row) for row in rows]
        # Pending questions report evidence-backed action state; a task is replaced only by a later explicit status.
        if "pending" in question.casefold():
            facts = self.facts(token, kind="action")
            latest_time = utc(now or datetime.now(timezone.utc))
            facts = [fact for fact in facts if fact["starts_utc"] <= latest_time]
            originating = {(fact["value"]["text"].casefold(), (fact["value"]["owner"] or "").casefold())
                           for fact in facts if fact["meeting_id"] in ids}
            latest = {}
            for fact in facts:
                key = (fact["value"]["text"].casefold(), (fact["value"]["owner"] or "").casefold())
                if key in originating:
                    latest[key] = fact
            pending = [fact for fact in latest.values() if fact["value"]["status"] == "pending"]
            text = "\n".join(fact["value"]["text"] + " — " + (fact["value"]["owner"] or "Owner unspecified") for fact in pending)
            citations = self._fact_citations(token, pending)
            if not pending:
                text = "No evidence-backed pending action items were found in the selected meetings."
        return self._save_answer(token, chat_id, question, text, citations,
                                 selected if len(ids) == 1 else None, ids)

    @staticmethod
    def _citation(row):
        return {key: row[key] for key in ("id", "meeting_id", "start", "end", "text", "local_date", "timezone")}

    def _fact_citations(self, token, facts):
        citations = {}
        for fact in facts:
            segments = {row["id"]: row for row in self.transcript(token, fact["meeting_id"])}
            for evidence in fact["value"]["evidence"]:
                row = segments.get(evidence["segment_id"])
                if row:
                    citations[row["id"]] = self._citation(row)
        return list(citations.values())

    def _answer_changes(self, token, chat_id, question, ids, selected):
        facts = [fact for fact in self.facts(token, kind="decision") if fact["meeting_id"] in ids]
        by_id = {fact["id"]: fact for fact in facts}
        pairs = [(by_id[fact["supersedes"]], fact) for fact in facts if fact["supersedes"] in by_id]
        if pairs:
            text = "\n".join(f"Earlier: {old['value']['text']}. Later: {new['value']['text']}."
                             for old, new in pairs)
            citations = self._fact_citations(token, [fact for pair in pairs for fact in pair])
        else:
            text, citations = "No explicit decision-change evidence was found in the next meeting.", []
        return self._save_answer(token, chat_id, question, text, citations, selected, [selected])

    def _save_answer(self, token, chat_id, question, text, citations, selected, scope):
        with self.connect() as db:
            user = self._user(db, token)
            self._chat(db, user, chat_id)
            for citation in citations:
                self._meeting(db, user, citation["meeting_id"])
            if selected:
                self._meeting(db, user, selected)
                db.execute("UPDATE chats SET meeting_id=? WHERE id=?", (selected, chat_id))
            else:
                db.execute("UPDATE chats SET meeting_id=NULL WHERE id=?", (chat_id,))
            db.execute("UPDATE chats SET scope=? WHERE id=?", (json.dumps(scope), chat_id))
            for role, content, refs in (("user", question, []), ("assistant", text, citations)):
                db.execute("INSERT INTO messages(chat_id,role,text,citations) VALUES(?,?,?,?)",
                           (chat_id, role, content, json.dumps(refs)))
        return {"answer": text, "citations": citations}

    def delete_meeting(self, token, meeting_id):
        with self.lock, self.connect() as db:
            user = self._user(db, token)
            self._meeting(db, user, meeting_id)
            ids = [row[0] for row in db.execute("SELECT id FROM segments WHERE meeting_id=?", (meeting_id,))]
            db.executemany("INSERT OR IGNORE INTO vector_deletions VALUES(?,?)", [(user, key) for key in ids])
            # Invalidate every chat that has cited this meeting, including cross-meeting sessions.
            for row in db.execute("SELECT id,citations FROM messages WHERE chat_id IN (SELECT id FROM chats WHERE user_id=?)", (user,)).fetchall():
                if any(c.get("meeting_id") == meeting_id for c in json.loads(row["citations"])):
                    db.execute("DELETE FROM messages WHERE chat_id=(SELECT chat_id FROM messages WHERE id=?)", (row["id"],))
            db.execute("DELETE FROM meetings WHERE id=? AND user_id=?", (meeting_id, user))
        return self.cleanup_vectors(token)

    def cleanup_vectors(self, token):
        with self.lock, self.connect() as db:
            user = self._user(db, token)
            ids = [row[0] for row in db.execute("SELECT segment_id FROM vector_deletions WHERE user_id=?", (user,))]
            if ids:
                self._collection(user).delete(ids=ids)
                db.executemany("DELETE FROM vector_deletions WHERE segment_id=? AND user_id=?", [(key, user) for key in ids])
        return len(ids)
