#!/usr/bin/env bash
set -u

TARGET="${1:-hunyuan}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES_DIR="${REPO_ROOT}/engines_src"
mkdir -p "${ENGINES_DIR}"

echo ">>> [1/2] Installing core Studio server dependencies..."
python -m pip install -q --upgrade pip setuptools wheel ninja
python -m pip install -q -r "${REPO_ROOT}/requirements.txt" || exit 1

# Fail loudly if core server packages cannot be imported
python -c "import fastapi, uvicorn, multipart, PIL, numpy, trimesh, rembg, huggingface_hub; print('Core Studio packages OK')" || exit 1

pin_hf_stack() {
  # Pin transformers 4.46.3 (transformers>=5.0 breaks Dinov2 SingleImageEncoder state_dict keys)
  python -m pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub>=0.25.0,<1.0" "tokenizers<0.21" || exit 1
}

install_hunyuan() {
  echo ">>> [2/2] Setting up Tencent Hunyuan3D-2 (Colab T4 & RTX compatible)..."
  if [ ! -d "${ENGINES_DIR}/Hunyuan3D-2" ]; then
    git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git "${ENGINES_DIR}/Hunyuan3D-2" || exit 1
  fi

  python -m pip install -q accelerate einops omegaconf safetensors pymeshlab pygltflib xatlas opencv-python-headless scikit-image imageio pyyaml timm tqdm psutil pybind11 gradio || true
  pin_hf_stack
  (cd "${ENGINES_DIR}/Hunyuan3D-2" && python -m pip install -q --no-deps -e .) || true

  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9}"
  if [ -d "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer" ]; then
    (cd "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer" && python -m pip install -q --no-build-isolation .) || true
  fi
  if [ -d "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer" ]; then
    (cd "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer" && (bash compile_mesh_painter.sh || python -m pip install -q --no-build-isolation .)) || true
  fi
  python -c "import custom_rasterizer; print('PBR custom_rasterizer OK')" || echo "WARNING: custom_rasterizer not compiled (geometry + fast projection still work)"

  PYTHONPATH="${ENGINES_DIR}/Hunyuan3D-2:${PYTHONPATH:-}" python -c "import transformers, diffusers, timm, skimage, trimesh; assert transformers.__version__.startswith('4.'); from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('Hunyuan3D-2 import OK')" || exit 1
  echo ">>> Hunyuan3D-2 ready."
}

install_triposg() {
  echo ">>> [2/2] Setting up VAST-AI TripoSG..."
  if [ ! -d "${ENGINES_DIR}/TripoSG" ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git "${ENGINES_DIR}/TripoSG" || exit 1
  fi

  python -m pip install -q ninja wheel setuptools trimesh einops omegaconf safetensors accelerate pymeshlab scikit-image imageio pyyaml peft jaxtyping opencv-python-headless || true
  python -m pip install -q --no-build-isolation diso || python -m pip install -q --no-build-isolation "git+https://github.com/SarahWeiii/diso.git" || exit 1
  python -m pip install -q -r "${ENGINES_DIR}/TripoSG/requirements.txt" || true
  pin_hf_stack

  PYTHONPATH="${ENGINES_DIR}/TripoSG:${PYTHONPATH:-}" python -c "import diso; from triposg.pipelines.pipeline_triposg import TripoSGPipeline; print('TripoSG import OK')" || exit 1
  echo ">>> TripoSG ready."
}

install_triposr() {
  echo ">>> [2/2] Setting up VAST-AI TripoSR..."
  if [ ! -d "${ENGINES_DIR}/TripoSR" ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git "${ENGINES_DIR}/TripoSR" || exit 1
  fi

  python -m pip install -q omegaconf einops trimesh scikit-image imageio xatlas opencv-python-headless rembg onnxruntime || true
  python -m pip install -q -r "${ENGINES_DIR}/TripoSR/requirements.txt" || true
  python -m pip install -q --no-build-isolation "git+https://github.com/tatsy/torchmcubes.git" || exit 1

  PYTHONPATH="${ENGINES_DIR}/TripoSR:${PYTHONPATH:-}" python -c "import torchmcubes; from tsr.system import TSR; print('TripoSR import OK')" || exit 1
  echo ">>> TripoSR ready."
}

install_trellis() {
  echo ">>> [2/2] Setting up Microsoft TRELLIS..."
  if [ ! -d "${ENGINES_DIR}/TRELLIS" ]; then
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git "${ENGINES_DIR}/TRELLIS" || exit 1
  fi

  python -m pip install -q xformers pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy rembg onnxruntime timm scikit-image plyfile trimesh xatlas igraph || true
  python -m pip install -q "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" || true
  python -m pip install -q spconv-cu121 || python -m pip install -q spconv-cu120 || true
  python -m pip install -q kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html || true
  python -m pip install -q --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git" || true
  pin_hf_stack

  ATTN_BACKEND=xformers SPCONV_ALGO=native PYTHONPATH="${ENGINES_DIR}/TRELLIS:${PYTHONPATH:-}" python -c "from trellis.pipelines import TrellisImageTo3DPipeline; print('TRELLIS import OK')" || exit 1
  echo ">>> Microsoft TRELLIS ready."
}

case "${TARGET}" in
  hunyuan) install_hunyuan ;;
  trellis) install_trellis ;;
  triposg) install_triposg ;;
  triposr) install_triposr ;;
  all)
    install_hunyuan
    install_triposg
    install_triposr
    install_trellis
    ;;
  *)
    echo "Usage: bash scripts/setup_engines.sh [hunyuan|trellis|triposg|triposr|all]"
    exit 1
    ;;
esac
