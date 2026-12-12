from dotenv import load_dotenv
from core.transcription import transcribe_media
from core.transcription_types import TranscriptionConfig
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


load_dotenv()

def spoken_language(value: str) -> str | None:
    choices = {"english": "en", "en": "en", "hindi": "hi", "hi": "hi",
               "hinglish": None, "mixed": None, "auto": None, "en-hi": "en-hi"}
    try:
        return choices[value.strip().lower()]
    except KeyError as error:
        raise ValueError("Choose English, Hindi, en-hi, or auto") from error


def run_pipeline(source: str, language: str = "english", *, provider: str = "faster-whisper",
                 allow_external_audio: bool = False) -> dict:
    print("starting AI Video Assistant")

    transcription = transcribe_media(source, TranscriptionConfig.from_env(
        provider=provider, language=spoken_language(language),
        allow_external_audio=allow_external_audio,
    ))
    transcript = transcription.text
    if not transcript:
        raise ValueError("No speech detected; downstream model calls were skipped")

    title = generate_title(transcript)

    summary = summarize(transcript)

    action_item = extract_action_items(transcript)

    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "transcription": transcription.to_dict(),
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }

if __name__ == "__main__":
    # CLI entry point
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hindi/en-hi/auto): ").strip() or "auto"
    provider = input("Provider (faster-whisper/whisper/sarvam): ").strip() or "faster-whisper"
    external = provider == "sarvam" and input("Send speech audio to Sarvam AI? Type yes: ").strip().lower() == "yes"
    print("Analysis and chat send transcript text to Mistral; PII redaction is not yet implemented.")
    result = run_pipeline(source, language, provider=provider, allow_external_audio=external)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")
