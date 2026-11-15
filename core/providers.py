"""Lazy local ASR and explicitly opted-in external translation."""
import io
import math
import os
import time
import wave

from core.transcription_types import SAMPLE_RATE, TranscriptSegment


class ProviderError(RuntimeError):
    pass


class RestrictedLanguageDetection:
    """Limit an explicitly selected language mode before decoding tokens."""
    def __init__(self, backend, languages):
        self.backend = backend
        self.tokens = frozenset(f"<|{code}|>" for code in languages)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def detect_language(self, encoded_audio):
        rankings = [[pair for pair in ranking if pair[0] in self.tokens]
                    for ranking in self.backend.detect_language(encoded_audio)]
        if any(not ranking for ranking in rankings):
            raise ProviderError("The model returned no scores for the selected languages")
        return rankings


def accepted_segment(segment):
    text = str(segment.get("text", "")).strip()
    silence = float(segment.get("no_speech_prob", 0))
    confidence = float(segment.get("avg_logprob", 0))
    compression = float(segment.get("compression_ratio", 1))
    if not text or not all(map(math.isfinite, (silence, confidence, compression))):
        return False
    # Don't reject quiet speech solely on no_speech_prob. These are heuristics,
    # not a guarantee against hallucinations or a music/overlap classifier.
    return not (silence > 0.6 and confidence < -1.0) and compression <= 2.4


class LocalProvider:
    def __init__(self, config):
        self.config = config
        if config.provider == "faster-whisper":
            from faster_whisper import WhisperModel
            self.model = WhisperModel(
                config.model, device="cpu", compute_type=config.compute_type,
                cpu_threads=config.cpu_threads, num_workers=config.workers,
            )
            if config.allowed_languages:
                if not set(config.allowed_languages) <= set(self.model.supported_languages):
                    raise ValueError("Selected languages are unsupported by this model")
                self.model.model = RestrictedLanguageDetection(self.model.model, config.allowed_languages)
        else:
            import torch
            import whisper
            torch.set_num_threads(config.cpu_threads)
            self.model = whisper.load_model(config.model, device="cpu")

    def _options(self):
        return dict(
            language=self.config.language, task="transcribe",
            condition_on_previous_text=False, beam_size=self.config.beam_size,
            temperature=0.0, no_speech_threshold=0.6,
            log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
        )

    def transcribe(self, audio):
        options = self._options()
        if self.config.provider == "faster-whisper":
            if options["language"] is None and self.config.shared_encoder:
                # A seed language skips the separate pre-encode. Multilingual
                # decoding overwrites the token using the actual encoded window.
                options.update(language="en", multilingual=True)
            segments, _ = self.model.transcribe(audio, vad_filter=False, **options)
            raw = (segment._asdict() for segment in segments)
        else:
            options["logprob_threshold"] = options.pop("log_prob_threshold")
            if options["beam_size"] == 1:
                options.pop("beam_size")
            raw = self.model.transcribe(audio, fp16=False, **options)["segments"]
        return [TranscriptSegment(float(s["start"]), float(s["end"]), s["text"].strip())
                for s in raw if accepted_segment(s)]



class SarvamProvider:
    def __init__(self, config, *, post=None, sleep=time.sleep):
        if not config.allow_external_audio:
            raise ProviderError("Sarvam sends audio to Sarvam AI; explicit external-audio opt-in is required")
        self.key = os.getenv("SARVAM_API_KEY")
        if not self.key:
            raise ProviderError("SARVAM_API_KEY is not configured")
        if post is None:
            import requests
            post = requests.post
        self.post, self.sleep, self.config = post, sleep, config

    def transcribe(self, audio):
        import numpy as np
        import requests
        if len(audio) > 25 * SAMPLE_RATE:
            raise ProviderError("Sarvam audio exceeds the 25-second request limit")
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            wav.writeframes((np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())
        for attempt in range(self.config.api_attempts):
            retry = False
            try:
                response = self.post(
                    "https://api.sarvam.ai/speech-to-text-translate",
                    headers={"api-subscription-key": self.key},
                    files={"file": ("speech.wav", data.getvalue(), "audio/wav")},
                    data={"model": os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")},
                    timeout=(10, 120), allow_redirects=False,
                )
                try:
                    if response.status_code == 429 or 500 <= response.status_code <= 599:
                        retry = True
                    elif response.status_code != 200:
                        raise ProviderError(f"Sarvam rejected the request (HTTP {response.status_code})")
                    else:
                        try:
                            text = response.json()["transcript"]
                        except (ValueError, KeyError, TypeError) as exc:
                            raise ProviderError("Sarvam returned an invalid transcript response") from exc
                        if not isinstance(text, str):
                            raise ProviderError("Sarvam returned a non-text transcript")
                        return [TranscriptSegment(0, len(audio) / SAMPLE_RATE, text.strip(),
                                                  timestamp_precision="chunk")] if text.strip() else []
                finally:
                    response.close()
            except (requests.Timeout, requests.ConnectionError):
                retry = True
            if retry and attempt + 1 < self.config.api_attempts:
                self.sleep(min(2**attempt, 8))
        raise ProviderError("Sarvam failed after bounded retries; no partial transcript was accepted")


def make_provider(config):
    return SarvamProvider(config) if config.provider == "sarvam" else LocalProvider(config)
