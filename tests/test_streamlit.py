from unittest.mock import MagicMock, patch
from pathlib import Path

from core.transcription_types import TranscriptSegment, TranscriptionResult


def test_streamlit_analysis_and_html_escaping():
    from streamlit.testing.v1 import AppTest
    transcript = TranscriptionResult([TranscriptSegment(1, 2, "<script>bad</script>")], 3, "faster-whisper")
    with patch("core.transcription.transcribe_media", return_value=transcript) as transcribe, \
         patch("core.summarizer.generate_title", return_value="Meeting"), \
         patch("core.summarizer.summarize", return_value="Summary"), \
         patch("core.extractor.extract_action_items", return_value="Actions"), \
         patch("core.extractor.extract_key_decisions", return_value="Decisions"), \
         patch("core.extractor.extract_questions", return_value="Questions"), \
         patch("core.rag_engine.build_rag_chain", return_value=MagicMock()):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
        assert not app.exception
        app.text_input[0].set_value("meeting.wav")
        app.button[0].click().run()
        assert not app.exception
        assert app.session_state["result"]["transcription"]["segments"][0]["start"] == 1
        assert transcribe.call_args.args[1].provider == "faster-whisper"
        assert any("&lt;script&gt;" in markdown.value for markdown in app.markdown)
