import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask

from app.config import MAX_UPLOAD_MB, REPO_ROOT, detect_gpu_info
from app.engines.base import GenerateOptions
from app.engines.registry import get_engine, list_engines
from app.postprocess import postprocess_glb
from app.storage import EphemeralJobStore

store = EphemeralJobStore()
STATIC_INDEX = REPO_ROOT / "static" / "index.html"


async def _periodic_cleanup() -> None:
    while True:
        await asyncio.sleep(60)
        store.cleanup_expired()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_periodic_cleanup())
    try:
        yield
    finally:
        task.cancel()
        store.cleanup_expired()


app = FastAPI(
    title="3D Model Studio (Zero-Storage)",
    description="Personal multi-engine Image-to-3D GLB generator with auto-delete after download.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="UI file not found")
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/status")
async def status():
    return {
        "zero_storage": True,
        "gpu": detect_gpu_info(),
        "engines": list_engines(),
        "active_temp_jobs": store.list_active_count(),
    }


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    engine: str = Form("trellis"),
    remove_bg: bool = Form(True),
    enable_texture: bool = Form(True),
    texture_size: int = Form(1024),
    normalize_unity: bool = Form(True),
    seed: int = Form(42),
):
    eng = get_engine(engine)
    if eng is None:
        raise HTTPException(status_code=400, detail=f"Unknown engine: {engine}")
    if not eng.is_installed():
        raise HTTPException(
            status_code=400,
            detail=f"{eng.name} is not installed on this server yet. Run scripts/setup_engines.sh {engine}.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit")

    job = store.create_job(engine=engine)
    upload_path = store.save_upload(job.job_id, file.filename or "input.png", raw_bytes)
    raw_glb = job.job_dir / "raw_output.glb"
    final_glb = job.job_dir / "final_output.glb"

    options = GenerateOptions(
        remove_bg=remove_bg,
        enable_texture=enable_texture,
        texture_size=texture_size,
        seed=seed,
    )

    t0 = time.time()
    try:
        await asyncio.to_thread(eng.generate, upload_path, raw_glb, options)
        # Immediately erase source image after generation
        store.delete_upload(job.job_id)

        if normalize_unity:
            await asyncio.to_thread(postprocess_glb, raw_glb, final_glb, 1.78, True, 0)
            if raw_glb.exists():
                raw_glb.unlink(missing_ok=True)
        else:
            raw_glb.replace(final_glb)

        # Remove any temporary clean input artifact created during inference
        clean_tmp = job.job_dir / "_clean_input.png"
        if clean_tmp.exists():
            clean_tmp.unlink(missing_ok=True)

        store.register_glb(job.job_id, final_glb)
    except Exception as exc:
        store.delete_job(job.job_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    elapsed = round(time.time() - t0, 2)
    size_kb = round(final_glb.stat().st_size / 1024.0, 1)
    return {
        "job_id": job.job_id,
        "engine": engine,
        "preview_url": f"/api/preview/{job.job_id}",
        "download_url": f"/api/download/{job.job_id}",
        "file_size_kb": size_kb,
        "duration_sec": elapsed,
        "input_deleted": True,
    }


@app.get("/api/preview/{job_id}")
async def preview_glb(job_id: str):
    glb_path = store.get_glb_path(job_id)
    if not glb_path:
        raise HTTPException(status_code=404, detail="Model expired or already deleted")
    return FileResponse(
        path=str(glb_path),
        media_type="model/gltf-binary",
        filename=f"preview_{job_id[:8]}.glb",
    )


@app.get("/api/download/{job_id}")
async def download_glb(job_id: str):
    glb_path = store.get_glb_path(job_id)
    if not glb_path:
        raise HTTPException(status_code=404, detail="Model expired or already deleted")
    return FileResponse(
        path=str(glb_path),
        media_type="model/gltf-binary",
        filename=f"3d_model_{job_id[:8]}.glb",
        background=BackgroundTask(store.delete_job, job_id),
    )


@app.delete("/api/job/{job_id}")
async def delete_job(job_id: str):
    deleted = store.delete_job(job_id)
    return {"deleted": deleted, "job_id": job_id}
