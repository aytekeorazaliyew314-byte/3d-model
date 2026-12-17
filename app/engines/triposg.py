import os
import subprocess
import sys
from pathlib import Path

from app.config import ENGINES_ROOT
from app.engines.base import (
    Base3DEngine,
    GenerateOptions,
    ProgressCallback,
    clear_vram,
    remove_background,
)


class TripoSGEngine(Base3DEngine):
    id = "triposg"
    name = "VAST-AI TripoSG"
    min_vram_gb = 12
    supports_texture = False
    descriptions = {
        "kk": "T4 (15 GB) GPU-да ең тұрақты және жылдам істейтін жоғары детальді геометрия генераторы.",
        "ru": "Самый стабильный и быстрый генератор высокодетализированной геометрии для T4 (15 ГБ).",
        "en": "Fast, T4-friendly high-detail 3D mesh generator (geometry focused).",
    }

    def __init__(self) -> None:
        self.repo_dir = ENGINES_ROOT / "TripoSG"

    def is_installed(self) -> bool:
        return (self.repo_dir / "scripts" / "inference_triposg.py").exists() or (
            self.repo_dir / "triposg"
        ).exists()

    def generate(
        self,
        image_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        if not self.is_installed():
            raise RuntimeError(
                "TripoSG is not installed. Run: bash scripts/setup_engines.sh triposg"
            )

        proc_img_path = image_path
        if options.remove_bg:
            if progress_cb:
                progress_cb("remove_bg", "Removing image background...")
            proc_img_path = out_glb_path.parent / "_clean_input.png"
            remove_background(image_path, proc_img_path)

        if progress_cb:
            progress_cb("generating_shape", "Running TripoSG 3D geometry generation...")

        infer_script = self.repo_dir / "scripts" / "inference_triposg.py"
        cmd = [
            sys.executable,
            "-m",
            "scripts.inference_triposg",
            "--image-input",
            str(proc_img_path),
            "--output-path",
            str(out_glb_path),
        ]
        if infer_script.exists() and "--seed" in infer_script.read_text(encoding="utf-8", errors="ignore"):
            cmd.extend(["--seed", str(options.seed)])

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
        if res.returncode != 0 or not out_glb_path.exists():
            raise RuntimeError(f"TripoSG failed: {res.stderr[-800:]}")
        return out_glb_path
