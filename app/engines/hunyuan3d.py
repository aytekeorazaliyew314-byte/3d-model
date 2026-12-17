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


def _emit(cb: ProgressCallback, stage: str, msg: str) -> None:
    print(f"[Hunyuan3D] {stage}: {msg}", flush=True)
    if cb is not None:
        cb(stage, msg)


class Hunyuan3DEngine(Base3DEngine):
    id = "hunyuan3d"
    name = "Tencent Hunyuan3D-2"
    min_vram_gb = 14
    supports_texture = True
    descriptions = {
        "kk": "Өте жоғары деталь және PBR текстура. T4 (15GB) GPU-да автоматты түрде 2mini/low-VRAM режимінде істейді.",
        "ru": "Высокая детализация и текстуры. На T4 (15 ГБ) автоматически использует режим 2mini/low-VRAM.",
        "en": "High-detail geometry & textures with automatic low-VRAM (2mini) support on 15GB T4 GPUs.",
    }

    def __init__(self) -> None:
        self.repo_v2 = ENGINES_ROOT / "Hunyuan3D-2"
        self.repo_v21 = ENGINES_ROOT / "Hunyuan3D-2.1"

    def is_installed(self) -> bool:
        return (self.repo_v2 / "hy3dgen").exists() or (self.repo_v21 / "hy3dshape").exists()

    def _get_vram_gb(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            pass
        return 0.0

    def generate(
        self,
        image_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        if not self.is_installed():
            raise RuntimeError(
                "Hunyuan3D is not installed. Run: bash scripts/setup_engines.sh hunyuan"
            )

        proc_img_path = image_path
        if options.remove_bg:
            _emit(progress_cb, "remove_bg", "Removing image background...")
            proc_img_path = out_glb_path.parent / "_clean_input.png"
            remove_background(image_path, proc_img_path)

        if (self.repo_v2 / "hy3dgen").exists():
            return self._generate_v2(proc_img_path, out_glb_path, options, progress_cb)
        return self._generate_v21(proc_img_path, out_glb_path, options, progress_cb)

    def _generate_v2(
        self,
        proc_img_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        import torch
        from PIL import Image

        if str(self.repo_v2) not in sys.path:
            sys.path.insert(0, str(self.repo_v2))

        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        vram_gb = self._get_vram_gb()
        pil_img = Image.open(proc_img_path).convert("RGBA")

        _emit(
            progress_cb,
            "loading_model",
            "Downloading / loading Hunyuan3D shape model (first run takes 2-5 min)...",
        )
        if vram_gb <= 17.0:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mini",
                subfolder="hunyuan3d-dit-v2-mini",
                torch_dtype=torch.float16,
            )
        else:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2",
                torch_dtype=torch.float16,
            )

        _emit(progress_cb, "generating_shape", "Generating 3D geometry mesh...")
        try:
            mesh = shape_pipe(image=pil_img, num_inference_steps=20)[0]
        except TypeError:
            mesh = shape_pipe(image=pil_img)[0]

        del shape_pipe
        clear_vram()

        if options.enable_texture:
            try:
                _emit(
                    progress_cb,
                    "generating_texture",
                    "Downloading / painting PBR textures...",
                )
                if torch.cuda.device_count() > 1:
                    torch.cuda.set_device(1)
                from hy3dgen.texgen import Hunyuan3DPaintPipeline

                paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
                mesh = paint_pipe(mesh, image=pil_img)
                del paint_pipe
                clear_vram()
            except Exception as tex_err:
                print(
                    f"[Hunyuan3D] Texture paint skipped (falling back to clean geometry): {tex_err}",
                    flush=True,
                )
            finally:
                if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                    torch.cuda.set_device(0)

        mesh.export(str(out_glb_path))
        return out_glb_path

    def _generate_v21(
        self,
        proc_img_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        import torch
        from PIL import Image

        shape_dir = str(self.repo_v21 / "hy3dshape")
        paint_dir = str(self.repo_v21 / "hy3dpaint")
        for p in (shape_dir, paint_dir, str(self.repo_v21)):
            if p not in sys.path:
                sys.path.insert(0, p)

        try:
            from torchvision_fix import apply_fix

            apply_fix()
        except Exception:
            pass

        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        pil_img = Image.open(proc_img_path).convert("RGBA")
        _emit(progress_cb, "loading_model", "Loading Hunyuan3D-2.1 shape model...")
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2.1",
            torch_dtype=torch.float16,
        )
        raw_shape_path = out_glb_path.parent / "_shape_only.glb"
        _emit(progress_cb, "generating_shape", "Generating 3D geometry mesh...")
        mesh = shape_pipe(image=pil_img)[0]
        mesh.export(str(raw_shape_path))

        del shape_pipe
        clear_vram()

        if not options.enable_texture or not (self.repo_v21 / "hy3dpaint").exists():
            raw_shape_path.replace(out_glb_path)
            return out_glb_path

        prev_cwd = os.getcwd()
        try:
            _emit(progress_cb, "generating_texture", "Synthesizing PBR textures...")
            os.chdir(str(self.repo_v21))
            if torch.cuda.device_count() > 1:
                torch.cuda.set_device(1)

            from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

            tex_res = min(max(options.texture_size, 512), 768)
            conf = Hunyuan3DPaintConfig(6, tex_res)
            ckpt = self.repo_v21 / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth"
            if ckpt.exists():
                conf.realesrgan_ckpt_path = str(ckpt)
            conf.multiview_cfg_path = str(
                self.repo_v21 / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml"
            )
            conf.custom_pipeline = str(self.repo_v21 / "hy3dpaint" / "hunyuanpaintpbr")

            paint_pipe = Hunyuan3DPaintPipeline(conf)
            paint_pipe(
                mesh_path=str(raw_shape_path),
                image_path=str(proc_img_path),
                output_mesh_path=str(out_glb_path),
            )
            del paint_pipe
            clear_vram()
        except Exception as tex_err:
            print(
                f"[Hunyuan3D-2.1] Texture paint skipped (falling back to shape GLB): {tex_err}",
                flush=True,
            )
            if raw_shape_path.exists():
                raw_shape_path.replace(out_glb_path)
        finally:
            os.chdir(prev_cwd)
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                torch.cuda.set_device(0)
            if raw_shape_path.exists():
                raw_shape_path.unlink(missing_ok=True)

        return out_glb_path
