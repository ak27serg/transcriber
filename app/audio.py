import asyncio
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app import transcriber as tr

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB


def _to_wav(input_path: str) -> str:
    output = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    output.close()
    ffmpeg = shutil.which("ffmpeg")
    result = subprocess.run(
        [ffmpeg, "-y", "-i", input_path, "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", output.name],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        os.unlink(output.name)
        raise HTTPException(422, f"ffmpeg conversion failed: {result.stderr}")
    return output.name


def _build_response(segments: list[dict], language: str) -> dict:
    seg_list = []
    duration = 0.0
    for seg in segments:
        offsets = seg.get("offsets", {})
        start = offsets.get("from", 0) / 1000.0
        end = offsets.get("to", 0) / 1000.0
        text = seg.get("text", "").strip()
        seg_list.append({"start": start, "end": end, "text": text})
        duration = max(duration, end)
    text = " ".join(s["text"] for s in seg_list)
    return {"text": text, "segments": seg_list, "duration_seconds": duration, "language": language}


def _process(file_bytes: bytes, filename: str, language: str) -> dict:
    ext = Path(filename).suffix.lower() or ".bin"
    original = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    wav_path = None
    try:
        original.write(file_bytes)
        original.flush()
        original.close()
        wav_path = _to_wav(original.name)
        segments = tr.transcribe(wav_path, language=language)
        return _build_response(segments, language)
    finally:
        os.unlink(original.name)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)


async def process_upload(file: UploadFile, language: str) -> dict:
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 500 MB)")
    if not contents:
        raise HTTPException(400, "Empty file")
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, _process, contents, file.filename or "audio.bin", language
    )
