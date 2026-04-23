from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from app.audio import process_upload
from app.transcriber import check_deps, get_model_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_deps()
    get_model_path()
    yield


app = FastAPI(title="Transcriber", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": "base.en"}


@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Query(default="en"),
):
    if not file.filename:
        raise HTTPException(400, "No filename provided")
    return await process_upload(file, language)
