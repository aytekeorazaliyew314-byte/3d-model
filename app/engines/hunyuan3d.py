import os
import sys
import time
from pathlib import Path

from app.config import ENGINES_ROOT
from app.engines.base import (
    Base3DEngine,
    GenerateOptions,
    ProgressCallback,
    clear_vram,
    remove_background,
)
from app.fast_texture import project_image_to_mesh


def _emit(cb: ProgressCallback, stage: str, msg: str) -> None:
    print(f"[Hunyuan3D] {stage}: {msg}", flush=True)
    if cb is not None:
        cb(stage, msg)


def get_system_ram_gb() -> float:
    """Return total system RAM in GB using psutil or /proc/meminfo."""
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except Exception:
        pass
    return 0.0


class Hunyuan3DEngine(Base3DEngine):
    id = "hunyuan3d"
    name = "Tencent Hunyuan3D-2"
    min_vram_gb = 14
    supports_texture = True
    descriptions = {
        "kk": "Өте жоғары деталь және түс. T4 (15GB) GPU-да жылдам 2mini-turbo режимінде істейді.",
        "ru": "Высокая детализация и цвет. На T4 (15 ГБ) работает в быстром режиме 2mini-turbo.",
        "en": "High-detail geometry & colors with fast 2mini-turbo mode on 15GB T4 GPUs.",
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
        ram_gb = get_system_ram_gb()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pil_img = Image.open(proc_img_path).convert("RGBA")

        t_load = time.time()
        _emit(
            progress_cb,
            "loading_model",
            "Downloading / loading Hunyuan3D shape model (first run takes 2-5 min)...",
        )
        is_turbo = False
        if vram_gb <= 17.0:
            try:
                shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                    "tencent/Hunyuan3D-2mini",
                    subfolder="hunyuan3d-dit-v2-mini-turbo",
                    variant="fp16",
                    device=device,
                )
                is_turbo = True
            except Exception as turbo_err:
                print(
                    f"[Hunyuan3D] Turbo variant fallback to 2mini ({turbo_err})",
                    flush=True,
                )
                shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                    "tencent/Hunyuan3D-2mini",
                    subfolder="hunyuan3d-dit-v2-mini",
                    use_safetensors=True,
                    torch_dtype=torch.float16,
                    device=device,
                )
        else:
            shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2",
                torch_dtype=torch.float16,
                device=device,
            )

        if hasattr(shape_pipe, "to") and torch.cuda.is_available():
            try:
                shape_pipe.to(device)
            except Exception:
                pass
        print(
            f"[Hunyuan3D] Shape model loaded in {time.time() - t_load:.1f}s "
            f"(device={device}, turbo={is_turbo}, ram={ram_gb:.1f}GB)",
            flush=True,
        )

        t_shape = time.time()
        _emit(progress_cb, "generating_shape", "Generating 3D geometry mesh...")
        steps = 8 if is_turbo else 20
        try:
            mesh = shape_pipe(
                image=pil_img,
                num_inference_steps=steps,
                octree_resolution=256,
            )[0]
        except TypeError:
            try:
                mesh = shape_pipe(image=pil_img, num_inference_steps=steps)[0]
            except TypeError:
                mesh = shape_pipe(image=pil_img)[0]
        print(f"[Hunyuan3D] Shape generated in {time.time() - t_shape:.1f}s", flush=True)

        del shape_pipe
        clear_vram()

        if options.enable_texture:
            t_tex = time.time()
            if ram_gb > 0 and ram_gb < 20.0:
                _emit(
                    progress_cb,
                    "generating_texture",
                    f"System RAM is {ram_gb:.1f} GB (<20 GB) — applying fast low-RAM image color projection...",
                )
                mesh = project_image_to_mesh(mesh, pil_img)
                print(
                    f"[Hunyuan3D] Fast vertex color projection completed in {time.time() - t_tex:.1f}s",
                    flush=True,
                )
            else:
                try:
                    _emit(
                        progress_cb,
                        "generating_texture",
                        "Cleaning mesh & downloading / painting 6-view PBR textures...",
                    )
                    try:
                        from hy3dgen.shapegen import (
                            DegenerateFaceRemover,
                            FaceReducer,
                            FloaterRemover,
                        )

                        mesh = FloaterRemover()(mesh)
                        mesh = DegenerateFaceRemover()(mesh)
                        try:
                            mesh = FaceReducer()(mesh, max_facenum=40000)
                        except TypeError:
                            mesh = FaceReducer()(mesh)
                        print(
                            f"[Hunyuan3D] Reduced mesh faces to {len(mesh.faces)} before PBR paint",
                            flush=True,
                        )
                    except Exception as red_err:
                        print(f"[Hunyuan3D] Mesh reducer skipped: {red_err}", flush=True)

                    from hy3dgen.texgen import Hunyuan3DPaintPipeline

                    paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
                    if hasattr(paint_pipe, "enable_model_cpu_offload"):
                        paint_pipe.enable_model_cpu_offload()
                    mesh = paint_pipe(mesh, image=pil_img)
                    del paint_pipe
                    clear_vram()
                    print(f"[Hunyuan3D] Texture painted in {time.time() - t_tex:.1f}s", flush=True)
                except Exception as tex_err:
                    print(
                        f"[Hunyuan3D] Full PBR paint skipped after {time.time() - t_tex:.1f}s "
                        f"(falling back to fast color projection): {tex_err}",
                        flush=True,
                    )
                    mesh = project_image_to_mesh(mesh, pil_img)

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

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ram_gb = get_system_ram_gb()
        pil_img = Image.open(proc_img_path).convert("RGBA")
        t_load = time.time()
        _emit(progress_cb, "loading_model", "Loading Hunyuan3D-2.1 shape model...")
        shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2.1",
            torch_dtype=torch.float16,
            device=device,
        )
        print(f"[Hunyuan3D-2.1] Shape model loaded in {time.time() - t_load:.1f}s", flush=True)

        raw_shape_path = out_glb_path.parent / "_shape_only.glb"
        t_shape = time.time()
        _emit(progress_cb, "generating_shape", "Generating 3D geometry mesh...")
        mesh = shape_pipe(image=pil_img)[0]
        mesh.export(str(raw_shape_path))
        print(f"[Hunyuan3D-2.1] Shape generated in {time.time() - t_shape:.1f}s", flush=True)

        del shape_pipe
        clear_vram()

        if not options.enable_texture or not (self.repo_v21 / "hy3dpaint").exists():
            raw_shape_path.replace(out_glb_path)
            return out_glb_path

        if ram_gb > 0 and ram_gb < 20.0:
            _emit(
                progress_cb,
                "generating_texture",
                f"System RAM is {ram_gb:.1f} GB (<20 GB) — applying fast low-RAM image color projection...",
            )
            mesh = project_image_to_mesh(mesh, pil_img)
            mesh.export(str(out_glb_path))
            raw_shape_path.unlink(missing_ok=True)
            return out_glb_path

        prev_cwd = os.getcwd()
        t_tex = time.time()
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
            print(f"[Hunyuan3D-2.1] Texture painted in {time.time() - t_tex:.1f}s", flush=True)
        except Exception as tex_err:
            print(
                f"[Hunyuan3D-2.1] Texture paint skipped after {time.time() - t_tex:.1f}s "
                f"(falling back to fast color projection): {tex_err}",
                flush=True,
            )
            mesh = project_image_to_mesh(mesh, pil_img)
            mesh.export(str(out_glb_path))
        finally:
            os.chdir(prev_cwd)
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                torch.cuda.set_device(0)
            if raw_shape_path.exists():
                raw_shape_path.unlink(missing_ok=True)

        return out_glb_path
