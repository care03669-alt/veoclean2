import os
import uuid
import asyncio
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import shutil

from watermark_remover import remove_watermark_lama

app = FastAPI(title="VeoClean API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# In-memory job tracker
jobs: dict[str, dict] = {}


@app.get("/")
def root():
    return {"status": "VeoClean API is running 🚀"}


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Terima video, simpan, kembalikan job_id."""
    if not file.content_type.startswith("video/"):
        raise HTTPException(400, "File harus berupa video")

    ext = Path(file.filename).suffix or ".mp4"
    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}{ext}"

    with open(input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "uploaded",
        "step": 0,
        "progress": 0,
        "input": str(input_path),
        "output": None,
        "error": None,
    }

    return {"job_id": job_id, "filename": file.filename}


@app.post("/process/{job_id}")
async def process_video(
    job_id: str,
    background_tasks: BackgroundTasks,
    method: str = "deep",
    intensity: int = 85,
    radius: int = 24,
    position: str = "auto",
):
    """Mulai proses penghapusan watermark di background."""
    if job_id not in jobs:
        raise HTTPException(404, "Job tidak ditemukan")
    if jobs[job_id]["status"] == "processing":
        raise HTTPException(400, "Video sedang diproses")

    jobs[job_id]["status"] = "processing"
    jobs[job_id]["progress"] = 0

    background_tasks.add_task(
        run_removal,
        job_id,
        method,
        intensity,
        radius,
        position,
    )

    return {"job_id": job_id, "status": "processing"}


@app.get("/status/{job_id}")
def get_status(job_id: str):
    """Cek status pemrosesan."""
    if job_id not in jobs:
        raise HTTPException(404, "Job tidak ditemukan")
    return jobs[job_id]


@app.get("/download/{job_id}")
def download_result(job_id: str):
    """Unduh video hasil."""
    if job_id not in jobs:
        raise HTTPException(404, "Job tidak ditemukan")
    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(400, f"Video belum selesai: {job['status']}")
    output_path = Path(job["output"])
    if not output_path.exists():
        raise HTTPException(500, "File output tidak ditemukan")
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=f"veoclean_{job_id[:8]}.mp4",
    )


# ── Background task ──────────────────────────────────────────────────────────

async def run_removal(job_id, method, intensity, radius, position):
    job = jobs[job_id]
    input_path = job["input"]
    output_path = str(OUTPUT_DIR / f"{job_id}_clean.mp4")

    try:
        def update(step: int, progress: int):
            job["step"] = step
            job["progress"] = progress

        await asyncio.to_thread(
            remove_watermark_lama,
            input_path,
            output_path,
            intensity=intensity,
            radius=radius,
            position=position,
            progress_callback=update,
        )

        job["status"] = "done"
        job["progress"] = 100
        job["output"] = output_path

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
