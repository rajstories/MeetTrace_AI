"""Download both small-model weights before timing; does not run transcription."""
import whisper
from faster_whisper.utils import download_model

if __name__ == "__main__":
    # Download only; no simultaneous model objects or measured inference.
    import os
    cache = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "whisper")
    whisper._download(whisper._MODELS["small"], cache, False)
    download_model("small")
    print("Both small-model weight sets cached; ready for offline benchmarks.")
