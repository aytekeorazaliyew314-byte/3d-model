import os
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


class TrellisEngine(Base3DEngine):
    id = "trellis"
    name = "Microsoft TRELLIS"
    min_vram_gb = 15
    supports_texture = True
    descriptions = {
        "kk": "Фотореалистік PBR текстура және дәл бет-әлпет (MIT лицензиясы). T4/RTX GPU-да жұмыс істейді.",
        "ru": "Фотореалистичные PBR-текстуры и точные детали (лицензия MIT). Совместим с T4/RTX.",
        "en": "Photorealistic PBR textures & crisp geometry (MIT license). T4 & RTX compatible.",
    }

    def __init__(self) -> None:
        self.repo_dir = ENGINES_ROOT / "TRELLIS"

    def is_installed(self) -> bool:
        return (self.repo_dir / "trellis").exists()

    def generate(
        self,
        image_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        if not self.is_installed():
            raise RuntimeError(
                "Microsoft TRELLIS is not installed. Run: bash scripts/setup_engines.sh trellis"
            )

        import torch
        from PIL import Image

        # Must be set BEFORE importing trellis so T4 Turing GPUs use xformers instead of flash-attn
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major < 8:
                os.environ.setdefault("ATTN_BACKEND", "xformers")
        os.environ.setdefault("SPCONV_ALGO", "native")

        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils

        proc_img_path = image_path
        if options.remove_bg:
            if progress_cb:
                progress_cb("remove_bg", "Removing image background...")
            proc_img_path = out_glb_path.parent / "_clean_input.png"
            remove_background(image_path, proc_img_path)

        pil_img = Image.open(proc_img_path).convert("RGBA")

        if progress_cb:
            progress_cb("loading_model", "Downloading / loading Microsoft TRELLIS...")
        pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
        pipeline.cuda()

        if progress_cb:
            progress_cb("generating_shape", "Generating 3D structure & textures...")
        outputs = pipeline.run(pil_img, seed=options.seed)
        if progress_cb:
            progress_cb("generating_texture", "Baking PBR GLB mesh...")
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=options.simplify_ratio,
            texture_size=options.texture_size,
        )
        glb.export(str(out_glb_path))

        del outputs, glb, pipeline
        clear_vram()
        return out_glb_path
