import os
import subprocess
import sys
from pathlib import Path

from app.config import ENGINES_ROOT
from app.engines.base import Base3DEngine, GenerateOptions, ProgressCallback, clear_vram


class TripoSREngine(Base3DEngine):
    id = "triposr"
    name = "VAST-AI TripoSR (Fast)"
    min_vram_gb = 6
    supports_texture = True
    descriptions = {
        "kk": "Өте жылдам (5–10 сек) текстуралы модель. Аз жады бар (6 GB+) кез келген GPU-да істейді.",
        "ru": "Сверхбыстрая генерация с цветом (5–10 сек). Работает на любой видеокарте от 6 ГБ.",
        "en": "Ultra-fast (5–10s) vertex-colored GLB for 6GB+ GPUs and quick previews.",
    }

    def __init__(self) -> None:
        self.repo_dir = ENGINES_ROOT / "TripoSR"

    def is_installed(self) -> bool:
        return (self.repo_dir / "run.py").exists() and (self.repo_dir / "tsr").exists()

    def generate(
        self,
        image_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        if not self.is_installed():
            raise RuntimeError(
                "TripoSR is not installed. Run: bash scripts/setup_engines.sh triposr"
            )

        if progress_cb:
            progress_cb("generating_shape", "Running TripoSR fast 3D generation...")

        out_dir = out_glb_path.parent / "_tsr_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(self.repo_dir / "run.py"),
            str(image_path),
            "--output-dir",
            str(out_dir),
            "--model-save-format",
            "glb",
            "--mc-resolution",
            "256",
        ]
        if not options.remove_bg:
            cmd.append("--no-remove-bg")

        env = {
            **os.environ,
            "PYTHONPATH": str(self.repo_dir) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        }
        res = subprocess.run(
            cmd,
            cwd=str(self.repo_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        clear_vram()

        candidates = list(out_dir.rglob("*.glb"))
        if res.returncode != 0 or not candidates:
            raise RuntimeError(f"TripoSR failed: {res.stderr[-800:]}")
        candidates[0].replace(out_glb_path)
        return out_glb_path
