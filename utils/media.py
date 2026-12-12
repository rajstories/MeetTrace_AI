"""Bounded local media preparation. No shell interpolation; scoped artifacts."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlparse, parse_qs
import wave

from core.transcription_types import SAMPLE_RATE, TranscriptionConfig

# Do not let a disguised playlist open arbitrary URLs or local file references.
FORMATS = "wav,mp3,mov,matroska,webm,ogg,flac,aac,aiff"
EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".mov", ".mkv", ".webm", ".ogg", ".flac", ".aac", ".aiff"}


class MediaError(ValueError):
    pass


@dataclass(frozen=True)
class PreparedAudio:
    path: Path
    duration: float
    source_offset: float


def _run(args, timeout):
    try:
        return subprocess.run(args, check=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise MediaError("Install FFmpeg and ffprobe before processing media") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        # Do not expose media contents, local paths, or server error bodies in UI.
        raise MediaError("Media could not be decoded within the configured limits") from exc


def probe_media(path: Path, config: TranscriptionConfig):
    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        raise MediaError("Select a supported local audio/video file")
    if not 0 < path.stat().st_size <= config.max_file_bytes:
        raise MediaError("Media file is empty or exceeds the size limit")
    raw = _run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-format_whitelist", FORMATS, "-select_streams", "a:0",
        "-show_entries", "stream=start_time,duration:format=duration", "-of", "json",
        str(path.resolve()),
    ], min(config.media_timeout_seconds, 30))
    try:
        info = json.loads(raw.stdout)
        stream = info["streams"][0]
        duration = float(stream.get("duration", info.get("format", {}).get("duration", "nan")))
        offset = float(stream.get("start_time", 0))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise MediaError("Media must contain a valid audio stream and duration") from exc
    if not math.isfinite(duration) or not 0 < duration <= config.max_duration_seconds:
        raise MediaError("Media duration is unknown or exceeds the limit")
    if not math.isfinite(offset):
        raise MediaError("Invalid audio stream timestamp")
    return duration, max(0.0, offset)


def youtube_url(source: str) -> str:
    parsed = urlparse(source)
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port:
        raise MediaError("Use a standard HTTPS YouTube video URL")
    if parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        video_id = parse_qs(parsed.query).get("v", [""])[0] if parsed.path == "/watch" else parsed.path.removeprefix("/shorts/")
    elif parsed.hostname == "youtu.be":
        video_id = parsed.path.removeprefix("/")
    else:
        raise MediaError("Only YouTube video URLs are supported")
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise MediaError("Invalid YouTube video identifier")
    # Drop playlist, redirect and seek parameters. Transcribe the whole video.
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube(source, directory, config):
    import yt_dlp
    url = youtube_url(source)

    def reject(info, *, incomplete=False):
        if info.get("is_live"):
            return "Live streams are unsupported"
        if info.get("duration", 0) > config.max_duration_seconds:
            return "Video exceeds duration limit"
        if info.get("filesize", 0) > config.max_file_bytes:
            return "Video exceeds size limit"

    def progress(event):
        if event.get("downloaded_bytes", 0) > config.max_file_bytes:
            raise MediaError("Download exceeds size limit")

    options = {
        "format": "bestaudio/best", "outtmpl": str(directory / "source.%(ext)s"),
        "noplaylist": True, "max_filesize": config.max_file_bytes,
        "match_filter": reject, "progress_hooks": [progress], "quiet": True,
        "no_warnings": True, "socket_timeout": 30, "retries": 2,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
            if not info:
                raise MediaError("YouTube video was rejected by media limits")
            return Path(downloader.prepare_filename(info))
    except yt_dlp.utils.DownloadError as exc:
        raise MediaError("YouTube download failed") from exc


@contextmanager
def prepare_audio(source: str, config: TranscriptionConfig):
    with tempfile.TemporaryDirectory(prefix="meettrace-") as temp:
        directory = Path(temp)
        path = download_youtube(source, directory, config) if source.startswith(("https://", "http://")) else Path(source).expanduser().resolve()
        _, offset = probe_media(path, config)
        output = directory / "normalized.wav"
        # PCM format normalization, optional bounded gain; no silence removal,
        # time stretching or aggressive denoising that would hide quiet speech.
        _run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1",
            "-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS,
            "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-af", f"aresample=async=1,volume={config.gain_db}dB",
            "-t", str(config.max_duration_seconds + 0.1), "-c:a", "pcm_s16le", str(output),
        ], config.media_timeout_seconds)
        with wave.open(str(output), "rb") as audio:
            duration = audio.getnframes() / SAMPLE_RATE
        if not 0 < duration <= config.max_duration_seconds:
            raise MediaError("Decoded audio is empty or exceeds the duration limit")
        yield PreparedAudio(output, duration, offset)


def read_samples(path, start, end):
    import numpy as np
    with wave.open(str(path), "rb") as audio:
        audio.setpos(start)
        pcm = audio.readframes(end - start)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
