from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from streamlit.testing.v1 import AppTest

from core.meeting_memory import MeetingMemory


def test_memory_login_save_reopen_and_cited_question(tmp_path):
    store = MeetingMemory(tmp_path, embeddings=DeterministicFakeEmbedding(size=16))
    with patch("pages_meeting_memory.memory", return_value=store):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=10).run()
        app.sidebar.radio[0].set_value("Meeting memory").run()
        assert not app.exception
        app.text_input[0].set_value("local-user")
        app.text_input[1].set_value("strong-local-password")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        token = app.session_state["memory_token"]
        app.session_state["result"] = {
            "title": "Saved analysis",
            "transcription": {"segments": [{"start": 0, "end": 5, "text": "Maya owns payment integration.", "speaker": None}]},
        }
        app.run()
        save = next(button for button in app.button if button.label == "Save meeting")
        save.click().run()
        assert not app.exception
        meeting_id = store.meetings(token)[0]["id"]
        assert app.session_state["memory_selected"] == meeting_id
        app.chat_input[0].set_value("Who owns payment integration?").run()
        assert not app.exception
        chat = app.session_state["memory_chat"]
        assert "Maya" in store.history(token, chat)[-1]["text"]
        assert store.history(token, chat)[-1]["citations"]
        next(button for button in app.button if button.label == "Sign out").click().run()
        assert not app.exception
        assert app.session_state["result"] is None
        assert "memory_token" not in app.session_state
