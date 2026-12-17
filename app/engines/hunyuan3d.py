import os
import sys
from pathlib import Path

from app.config import ENGINES_ROOT
from app.engines.base import Base3DEngine, GenerateOptions, clear_vram, remove_background


class Hunyuan3DEngine(Base3DEngine):
    id = "hunyuan3d"
    name = "Tencent Hunyuan3D-2.1"
    min_vram_gb = 15
    supports_texture = True
    descriptions = {
        "kk": "Өте жоғары деталь және PBR текстура. Алдымен пішінді, сосын текстураны бөлек есептейді (T4/RTX4090).",
        "ru": "Максимальная детализация и PBR-текстуры. Последовательная выгрузка VRAM для экономии памяти.",
        "en": "Highest geometry fidelity & PBR texture synthesis with sequential VRAM offload.",
    }

    def __init__(self) -> None:
        self.repo_dir = ENGINES_ROOT / "Hunyuan3D-2.1"

    def is_installed(self) -> bool:
        return (self.repo_dir / "hy3dshape").exists()

    def generate(self, image_path: Path, out_glb_path: Path, options: GenerateOptions) -> Path:
        if not self.is_installed():
            raise RuntimeError(
                "Hunyuan3D-2.1 is not installed. Run: bash scripts/setup_engines.sh hunyuan"
            )

        import torch
        from PIL import Image

        shape_dir = str(self.repo_dir / "hy3dshape")
        paint_dir = str(self.repo_dir / "hy3dpaint")
        for p in (shape_dir, paint_dir, str(self.repo_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

        try:
            from torchvision_fix import apply_fix

            apply_fix()
        except Exception:
            pass

        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        proc_img_path = image_path
        if options.remove_bg:
            proc_img_path = out_glb_path.parent / "_clean_input.png"
            remove_background(image_path, proc_img_path)

        pil_img = Image.open(proc_img_path).convert("RGBA")

        # Stage 1: Shape generation
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2.1",
            torch_dtype=torch.float16,
        )
        raw_shape_path = out_glb_path.parent / "_shape_only.glb"
        mesh = shape_pipe(image=pil_img)[0]
        mesh.export(str(raw_shape_path))

        # Unload shape model before texture synthesis to fit in 15–16 GB VRAM
        del shape_pipe
        clear_vram()

        if not options.enable_texture or not (self.repo_dir / "hy3dpaint").exists():
            raw_shape_path.replace(out_glb_path)
            return out_glb_path

        # Stage 2: PBR Texture synthesis (uses GPU 1 if multi-GPU Kaggle 2xT4 is available)
        prev_cwd = os.getcwd()
        try:
            os.chdir(str(self.repo_dir))
            if torch.cuda.device_count() > 1:
                torch.cuda.set_device(1)

            from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

            tex_res = min(max(options.texture_size, 512), 768)
            conf = Hunyuan3DPaintConfig(6, tex_res)
            ckpt = self.repo_dir / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"
            if ckpt.exists():
                conf.realesrgan_ckpt_path = str(ckpt)
            conf.multiview_cfg_path = str(
                self.repo_dir / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml"
            )
            conf.custom_pipeline = str(self.repo_dir / "hy3dpaint" / "hunyuanpaintpbr")

            paint_pipe = Hunyuan3DPaintPipeline(conf)
            paint_pipe(
                mesh_path=str(raw_shape_path),
                image_path=str(proc_img_path),
                output_mesh_path=str(out_glb_path),
            )
            del paint_pipe
            clear_vram()
        finally:
            os.chdir(prev_cwd)
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                torch.cuda.set_device(0)
            if raw_shape_path.exists():
                raw_shape_path.unlink(missing_ok=True)

        return out_glb_path
