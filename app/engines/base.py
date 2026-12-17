import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional
from PIL import Image

ProgressCallback = Optional[Callable[[str, str], None]]


@dataclass
class GenerateOptions:
    remove_bg: bool = True
    enable_texture: bool = True
    texture_size: int = 1024
    seed: int = 42
    simplify_ratio: float = 0.90


def clear_vram() -> None:
    """Release PyTorch CUDA cache and Python objects between stages/models."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def remove_background(image_path: Path, out_path: Path) -> Path:
    """Strip background via rembg for cleaner 3D silhouettes; fall back to RGBA if unavailable."""
    img = Image.open(image_path).convert("RGBA")
    try:
        from rembg import remove

        cleaned = remove(img)
        cleaned.save(out_path)
        return out_path
    except Exception:
        img.save(out_path)
        return out_path


class Base3DEngine(ABC):
    id: str
    name: str
    min_vram_gb: int
    supports_texture: bool
    descriptions: Dict[str, str]

    @abstractmethod
    def is_installed(self) -> bool:
        """Return True if this engine's source repository or package is available."""

    @abstractmethod
    def generate(
        self,
        image_path: Path,
        out_glb_path: Path,
        options: GenerateOptions,
        progress_cb: ProgressCallback = None,
    ) -> Path:
        """Run Image-to-3D inference and write a .glb mesh to out_glb_path."""

    def info(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "min_vram_gb": self.min_vram_gb,
            "supports_texture": self.supports_texture,
            "installed": self.is_installed(),
            "descriptions": self.descriptions,
        }
