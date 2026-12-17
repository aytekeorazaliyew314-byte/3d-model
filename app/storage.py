import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from app.config import JOB_TTL_SECONDS, TEMP_JOBS_DIR


@dataclass
class JobRecord:
    job_id: str
    job_dir: Path
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    upload_path: Optional[Path] = None
    glb_path: Optional[Path] = None
    engine: str = ""
    status: str = "queued"
    stage: str = "queued"
    message: str = ""
    error: Optional[str] = None
    duration_sec: float = 0.0
    file_size_kb: float = 0.0


class EphemeralJobStore:
    """Zero-storage temporary job manager that deletes uploads after inference and GLBs after download."""

    def __init__(self, root_dir: Path = TEMP_JOBS_DIR, ttl_seconds: int = JOB_TTL_SECONDS):
        self.root_dir = Path(root_dir)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobRecord] = {}
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def create_job(self, engine: str = "") -> JobRecord:
        job_id = uuid.uuid4().hex
        job_dir = self.root_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        record = JobRecord(job_id=job_id, job_dir=job_dir, engine=engine)
        with self._lock:
            self._jobs[job_id] = record
        return record

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        duration_sec: Optional[float] = None,
        file_size_kb: Optional[float] = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            if status is not None:
                rec.status = status
                if status in ("ready", "error") and rec.finished_at is None:
                    rec.finished_at = time.time()
            if stage is not None:
                rec.stage = stage
            if message is not None:
                rec.message = message
            if error is not None:
                rec.error = error
            if duration_sec is not None:
                rec.duration_sec = duration_sec
            if file_size_kb is not None:
                rec.file_size_kb = file_size_kb

    def save_upload(self, job_id: str, filename: str, data: bytes) -> Path:
        safe_name = os.path.basename(filename or "input.png")
        ext = Path(safe_name).suffix.lower() or ".png"
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            ext = ".png"
        with self._lock:
            rec = self._jobs[job_id]
            target = rec.job_dir / f"input{ext}"
            target.write_bytes(data)
            rec.upload_path = target
            rec.status = "queued"
            return target

    def delete_upload(self, job_id: str) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec or not rec.upload_path:
                return
            path = rec.upload_path
            rec.upload_path = None
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def clean_job_files(self, job_id: str) -> None:
        """Delete temporary files on disk while keeping error metadata briefly for polling."""
        self.delete_upload(job_id)
        with self._lock:
            rec = self._jobs.get(job_id)
            job_dir = rec.job_dir if rec else (self.root_dir / job_id)
        shutil.rmtree(job_dir, ignore_errors=True)

    def register_glb(self, job_id: str, glb_path: Path) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec:
                rec.glb_path = glb_path
                rec.status = "ready"
                rec.stage = "ready"
                if rec.finished_at is None:
                    rec.finished_at = time.time()

    def get_glb_path(self, job_id: str) -> Optional[Path]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec or not rec.glb_path:
                return None
            return rec.glb_path if rec.glb_path.exists() else None

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.pop(job_id, None)
            job_dir = rec.job_dir if rec else (self.root_dir / job_id)
        existed = job_dir.exists()
        shutil.rmtree(job_dir, ignore_errors=True)
        return existed or (rec is not None)

    def cleanup_expired(self) -> int:
        now = time.time()
        expired_ids = []
        with self._lock:
            active_ids = set(self._jobs.keys())
            for jid, rec in self._jobs.items():
                # Never expire active jobs while downloading/generating
                if rec.status in ("queued", "running"):
                    continue
                if rec.status == "error" and rec.finished_at is not None:
                    if now - rec.finished_at > 300:
                        expired_ids.append(jid)
                elif rec.status == "ready" and rec.finished_at is not None:
                    ready_ttl = max(self.ttl_seconds, 1800)
                    if now - rec.finished_at > ready_ttl:
                        expired_ids.append(jid)
        removed = 0
        for jid in expired_ids:
            if self.delete_job(jid):
                removed += 1

        # Clean orphaned folders left on disk outside active memory registry
        if self.root_dir.exists():
            for child in self.root_dir.iterdir():
                if child.is_dir() and child.name not in active_ids:
                    try:
                        age = now - child.stat().st_mtime
                        if age > max(self.ttl_seconds, 1800):
                            shutil.rmtree(child, ignore_errors=True)
                            removed += 1
                    except OSError:
                        pass
        return removed

    def list_active_count(self) -> int:
        if not self.root_dir.exists():
            return 0
        return sum(1 for p in self.root_dir.iterdir() if p.is_dir())
