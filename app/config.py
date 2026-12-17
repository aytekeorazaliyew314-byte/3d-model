import os
import tempfile
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINES_ROOT = Path(os.environ.get("ENGINES_ROOT", str(REPO_ROOT / "engines_src")))
TEMP_JOBS_DIR = Path(
    os.environ.get("TEMP_JOBS_DIR", str(Path(tempfile.gettempdir()) / "3d_studio_jobs"))
)
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "900"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
DEFAULT_PORT = int(os.environ.get("PORT", "7860"))


def detect_gpu_info() -> Dict[str, Any]:
    """Return live CUDA GPU summary without failing if torch is absent."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "available": False,
                "count": 0,
                "name": "CPU Only (No CUDA GPU)",
                "vram_gb": 0.0,
                "total_vram_gb": 0.0,
            }
        count = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        primary_vram = round(props.total_memory / (1024 ** 3), 2)
        total_vram = round(
            sum(torch.cuda.get_device_properties(i).total_memory for i in range(count))
            / (1024 ** 3),
            2,
        )
        return {
            "available": True,
            "count": count,
            "name": props.name,
            "vram_gb": primary_vram,
            "total_vram_gb": total_vram,
        }
    except Exception:
        return {
            "available": False,
            "count": 0,
            "name": "PyTorch / CUDA not installed",
            "vram_gb": 0.0,
            "total_vram_gb": 0.0,
        }
