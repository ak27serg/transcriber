import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

WHISPER_CLI = os.environ.get("WHISPER_CLI", "/usr/local/bin/whisper-cli")
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).parent.parent / "models"))
MODEL_NAME = "ggml-base.en.bin"
MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"


def check_deps() -> None:
    if not Path(WHISPER_CLI).exists():
        raise RuntimeError("whisper-cli not found. Install with: brew install whisper-cpp")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install with: brew install ffmpeg")


def ensure_model() -> Path:
    model_path = MODELS_DIR / MODEL_NAME
    if model_path.exists():
        return model_path
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Downloading {MODEL_NAME} (~142 MB)...")
    result = subprocess.run(
        ["curl", "-L", "-o", str(model_path), MODEL_URL],
        capture_output=False,
    )
    if result.returncode != 0:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"Model download failed (exit {result.returncode})")
    return model_path


_model_path: Path | None = None


def get_model_path() -> Path:
    global _model_path
    if _model_path is None:
        _model_path = ensure_model()
    return _model_path


def transcribe(wav_path: str, language: str = "en") -> list[dict]:
    out_dir = tempfile.mkdtemp()
    out_base = os.path.join(out_dir, "out")
    try:
        result = subprocess.run(
            [
                WHISPER_CLI,
                "-m", str(get_model_path()),
                "-f", wav_path,
                "-l", language,
                "-oj",
                "-of", out_base,
                "--no-prints",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"whisper-cli failed: {result.stderr}")
        with open(f"{out_base}.json") as f:
            data = json.load(f)
        return data.get("transcription", [])
    finally:
        import shutil as _shutil
        _shutil.rmtree(out_dir, ignore_errors=True)
