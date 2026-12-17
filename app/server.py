import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.background import BackgroundTask

from app.config import MAX_UPLOAD_MB, REPO_ROOT, detect_gpu_info
from app.engines.base import Base3DEngine, GenerateOptions
from app.engines.hunyuan3d import get_system_ram_gb
from app.engines.registry import get_engine, list_engines
from app.postprocess import postprocess_glb
from app.storage import EphemeralJobStore

store = EphemeralJobStore()
_gpu_lock = asyncio.Lock()
_background_tasks: set[asyncio.Task] = set()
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
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="UI file not found")
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.get("/api/status")
async def status():
    return {
        "zero_storage": True,
        "gpu": detect_gpu_info(),
        "ram_gb": get_system_ram_gb(),
        "engines": list_engines(),
        "active_temp_jobs": store.list_active_count(),
    }


async def _run_generation_job(
    job_id: str,
    eng: Base3DEngine,
    upload_path: Path,
    raw_glb: Path,
    final_glb: Path,
    options: GenerateOptions,
    normalize_unity: bool,
) -> None:
    def progress_cb(stage: str, message: str) -> None:
        store.update_job(job_id, status="running", stage=stage, message=message)

    t0 = time.time()
    try:
        store.update_job(job_id, status="queued", stage="queued", message="Waiting for GPU...")
        async with _gpu_lock:
            store.update_job(job_id, status="running", stage="starting", message="Starting AI engine...")
            await asyncio.to_thread(eng.generate, upload_path, raw_glb, options, progress_cb)
            # Immediately erase source image after inference
            store.delete_upload(job_id)

            if normalize_unity:
                store.update_job(job_id, stage="postprocess", message="Normalizing scale for Unity...")
                await asyncio.to_thread(postprocess_glb, raw_glb, final_glb, 1.78, True, 0)
                if raw_glb.exists():
                    raw_glb.unlink(missing_ok=True)
            else:
                raw_glb.replace(final_glb)

            clean_tmp = final_glb.parent / "_clean_input.png"
            if clean_tmp.exists():
                clean_tmp.unlink(missing_ok=True)

            elapsed = round(time.time() - t0, 2)
            size_kb = round(final_glb.stat().st_size / 1024.0, 1)
            store.register_glb(job_id, final_glb)
            store.update_job(
                job_id,
                status="ready",
                stage="ready",
                message="Done",
                duration_sec=elapsed,
                file_size_kb=size_kb,
            )
            print(f"[Studio] Job {job_id[:8]} READY in {elapsed}s ({size_kb} KB)", flush=True)
    except Exception as exc:
        print(f"[Studio] Job {job_id[:8]} ERROR: {exc}", flush=True)
        store.clean_job_files(job_id)
        store.update_job(
            job_id,
            status="error",
            stage="error",
            message=str(exc),
            error=str(exc),
            duration_sec=round(time.time() - t0, 2),
        )


@app.post("/api/generate", status_code=202)
async def generate(
    file: UploadFile = File(...),
    engine: str = Form("hunyuan3d"),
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
            detail=f"{eng.name} is not installed on this server yet.",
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

    task = asyncio.create_task(
        _run_generation_job(job.job_id, eng, upload_path, raw_glb, final_glb, options, normalize_unity)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    return JSONResponse(
        status_code=202,
        content={
            "job_id": job.job_id,
            "engine": engine,
            "status": "queued",
            "poll_url": f"api/job/{job.job_id}",
        },
    )


@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    rec = store.get_job(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Job expired or deleted")

    elapsed = round(time.time() - rec.created_at, 1)
    payload = {
        "job_id": rec.job_id,
        "status": rec.status,
        "stage": rec.stage,
        "message": rec.message,
        "error": rec.error,
        "elapsed_sec": elapsed,
        "duration_sec": rec.duration_sec,
        "file_size_kb": rec.file_size_kb,
    }
    if rec.status == "ready":
        payload["preview_url"] = f"api/preview/{rec.job_id}"
        payload["download_url"] = f"api/download/{rec.job_id}"
    return payload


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
