from __future__ import annotations

import os
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from sleep_analyzer import analyze_sleep_video

app = FastAPI(title="SleepView Analysis Service")


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> JSONResponse:
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    fd, video_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(video_path, "wb") as f:
            f.write(await file.read())
        result = analyze_sleep_video(video_path)
        return JSONResponse(result)
    finally:
        os.remove(video_path)


# 실행: uvicorn server:app --host 0.0.0.0 --port 8000
