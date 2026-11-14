"""Lazy local ASR and explicitly opted-in external translation."""
import io
import math
import os
import time
import wave

from core.transcription_types import SAMPLE_RATE, TranscriptSegment


class ProviderError(RuntimeError):
    pass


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
                config.model, device="cpu", compute_type="int8",
                cpu_threads=config.cpu_threads, num_workers=config.workers,
            )
        else:
            import torch
            import whisper
            torch.set_num_threads(config.cpu_threads)
            self.model = whisper.load_model(config.model, device="cpu")

    def transcribe(self, audio):
        options = dict(
            language=self.config.language, task="transcribe",
            condition_on_previous_text=False, beam_size=self.config.beam_size,
            temperature=0.0, no_speech_threshold=0.6,
            log_prob_threshold=-1.0, compression_ratio_threshold=2.4,
        )
        if self.config.provider == "faster-whisper":
            segments, _ = self.model.transcribe(audio, vad_filter=False, **options)
            raw = (segment._asdict() for segment in segments)
        else:
            options["logprob_threshold"] = options.pop("log_prob_threshold")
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
