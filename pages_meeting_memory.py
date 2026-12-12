"""Streamlit view for authenticated persistent memory."""
import json
import os
from datetime import datetime, timezone

import streamlit as st

from core.meeting_evidence import MeetingFact
from core.meeting_memory import ClarificationRequired, MeetingMemory


@st.cache_resource
def memory():
    return MeetingMemory(os.getenv("MEETTRACE_MEMORY_DIR", ".meettrace"))


def render_memory():
    st.title("Meeting memory")
    st.caption("Stored locally in SQLite and Chroma. Evidence quotes include original media timestamps.")
    store = memory()
    token = st.session_state.get("memory_token")
    if not token:
        with st.form("memory_login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            create = st.checkbox("Create a local account")
            submitted = st.form_submit_button("Sign in")
        if submitted:
            try:
                if create:
                    store.register(username, password)
                st.session_state.memory_token = store.login(username, password)
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        return
    if st.button("Sign out"):
        store.logout(token)
        for key in list(st.session_state):
            if key.startswith("memory_"):
                del st.session_state[key]
        st.rerun()
    zone = st.text_input("Your timezone", value="Asia/Kolkata", key="memory_zone")
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(zone)
        meetings = store.meetings(token)
    except (ValueError, KeyError) as error:
        st.error(str(error))
        return

    result = st.session_state.get("result")
    if result and result.get("transcription", {}).get("segments"):
        with st.expander("Save latest analysis"):
            with st.form("memory_save"):
                title = st.text_input("Meeting title", value=result["title"])
                starts = st.text_input("Meeting start, with UTC offset", value=datetime.now(timezone.utc).isoformat())
                save = st.form_submit_button("Save meeting")
            if save:
                try:
                    from core.transcription_types import TranscriptSegment
                    segments = [TranscriptSegment(**segment) for segment in result["transcription"]["segments"]]
                    saved_id = store.create_meeting(token, title, datetime.fromisoformat(starts), zone, segments)
                    st.session_state.memory_selected = saved_id
                    st.success("Saved meeting and source timestamps")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

    choices = {meeting["id"]: f"{meeting['local_date']} · {meeting['title']}" for meeting in meetings}
    selected = st.selectbox("Meeting", [None, *choices], format_func=lambda key: choices.get(key, "Search all meetings"),
                            key="memory_selected")
    if st.session_state.get("memory_scope") != selected or "memory_chat" not in st.session_state:
        existing = [chat for chat in store.chats(token) if chat["meeting_id"] == selected]
        st.session_state.memory_chat = existing[0]["id"] if existing else store.create_chat(token, selected)
        st.session_state.memory_scope = selected
    if st.button("New conversation"):
        st.session_state.memory_chat = store.create_chat(token, selected)
        st.rerun()
    conversations = {chat["id"]: f"{chat['id'][:8]} · {chat['message_count']} messages"
                     for chat in store.chats(token) if chat["meeting_id"] == selected}
    st.selectbox("Saved conversation", list(conversations), key="memory_chat",
                 format_func=lambda key: conversations[key])
    chat_id = st.session_state.memory_chat
    if selected:
        segments = store.transcript(token, selected)
        with st.expander("Transcript and source IDs"):
            for segment in segments:
                st.text(f"[{segment['id']}] {segment['start']:.2f}–{segment['end']:.2f}s\n{segment['text']}")
        with st.expander("Store an evidence-backed action or decision"):
            st.caption("Every field must appear in an exact transcript quote. Decision revisions require explicit change evidence.")
            template = MeetingFact.model_json_schema()
            st.json(template, expanded=False)
            payload = st.text_area("Fact JSON", key="memory_fact")
            if st.button("Validate and save fact"):
                try:
                    store.add_fact(token, selected, json.loads(payload))
                    st.success("Saved with validated evidence")
                except (ValueError, TypeError) as error:
                    st.error(str(error))
            st.json(store.facts(token, selected), expanded=False)
        confirm_delete = st.checkbox("Delete this meeting and its saved chat evidence")
        if st.button("Delete meeting", disabled=not confirm_delete):
            try:
                store.delete_meeting(token, selected)
                for key in ("memory_selected", "memory_scope", "memory_chat"):
                    st.session_state.pop(key, None)
                st.rerun()
            except Exception:
                st.error("Deletion or vector cleanup failed. Reload the meeting list before retrying.")
    try:
        for message in store.history(token, chat_id):
            with st.chat_message(message["role"]):
                st.text(message["text"])
                if message["citations"]:
                    st.json(message["citations"], expanded=False)
        question = st.chat_input("Ask about a meeting, a date, pending work, or a later decision")
        if question:
            try:
                store.ask(token, chat_id, question, zone)
                st.rerun()
            except ClarificationRequired as error:
                st.info(str(error))
                st.json(error.meetings)
            except ValueError as error:
                st.error(str(error))
    except ValueError as error:
        st.error(str(error))
