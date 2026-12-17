#!/usr/bin/env bash
set -u

TARGET="${1:-hunyuan}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES_DIR="${REPO_ROOT}/engines_src"
mkdir -p "${ENGINES_DIR}"

echo ">>> [1/2] Installing core Studio server dependencies..."
python -m pip install -q --upgrade pip setuptools ninja
python -m pip install -q -r "${REPO_ROOT}/requirements.txt"

# Fail loudly if core server packages cannot be imported
python -c "import fastapi, uvicorn, multipart, PIL, numpy, trimesh, rembg, huggingface_hub; print('Core Studio packages OK')" || exit 1

install_hunyuan() {
  echo ">>> [2/2] Setting up Tencent Hunyuan3D-2 (Colab T4 & RTX compatible)..."
  if [ ! -d "${ENGINES_DIR}/Hunyuan3D-2" ]; then
    git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git "${ENGINES_DIR}/Hunyuan3D-2"
  fi
  # Install remaining dependencies without downgrading Colab's preinstalled CUDA PyTorch
  python -m pip install -q accelerate einops omegaconf safetensors pymeshlab pygltflib xatlas opencv-python-headless pybind11 gradio || true
  # Pin transformers 4.46.3 AFTER other packages so nothing bumps it (transformers>=5.0 breaks Dinov2 SingleImageEncoder state_dict keys)
  python -m pip install -q --force-reinstall "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub>=0.25.0,<1.0" "tokenizers<0.21" || exit 1
  python -c "import transformers; assert transformers.__version__.startswith('4.'), transformers.__version__; print('transformers OK:', transformers.__version__)" || exit 1
  (cd "${ENGINES_DIR}/Hunyuan3D-2" && python -m pip install -q --no-deps -e .) || true

  if [ -d "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer" ]; then
    (cd "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer" && python setup.py install) || true
  fi
  if [ -d "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer" ]; then
    (cd "${ENGINES_DIR}/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer" && python setup.py install) || true
  fi
  echo ">>> Hunyuan3D-2 ready."
}

install_trellis() {
  echo ">>> [2/2] Setting up Microsoft TRELLIS..."
  if [ ! -d "${ENGINES_DIR}/TRELLIS" ]; then
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git "${ENGINES_DIR}/TRELLIS"
  fi
  python -m pip install -q "transformers==4.46.3" "huggingface-hub>=0.25.0,<1.0" "tokenizers<0.21"
  python -m pip install -q xformers pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy rembg onnxruntime || true
  python -m pip install -q "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" || true
  python -m pip install -q spconv-cu121 || python -m pip install -q spconv-cu120 || true
  python -m pip install -q kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html || true
  python -m pip install -q "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation || true
  echo ">>> Microsoft TRELLIS ready."
}

install_triposg() {
  echo ">>> [2/2] Setting up VAST-AI TripoSG..."
  if [ ! -d "${ENGINES_DIR}/TripoSG" ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git "${ENGINES_DIR}/TripoSG"
  fi
  python -m pip install -q -r "${ENGINES_DIR}/TripoSG/requirements.txt" || true
  python -m pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface-hub>=0.25.0,<1.0" "tokenizers<0.21" || exit 1
  echo ">>> TripoSG ready."
}

install_triposr() {
  echo ">>> [2/2] Setting up VAST-AI TripoSR..."
  if [ ! -d "${ENGINES_DIR}/TripoSR" ]; then
    git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git "${ENGINES_DIR}/TripoSR"
  fi
  python -m pip install -q -r "${ENGINES_DIR}/TripoSR/requirements.txt" || true
  python -m pip install -q "git+https://github.com/tatsy/torchmcubes.git" || true
  echo ">>> TripoSR ready."
}

case "${TARGET}" in
  hunyuan) install_hunyuan ;;
  trellis) install_trellis ;;
  triposg) install_triposg ;;
  triposr) install_triposr ;;
  all)
    install_hunyuan
    install_trellis
    install_triposg
    install_triposr
    ;;
  *)
    echo "Usage: bash scripts/setup_engines.sh [hunyuan|trellis|triposg|triposr|all]"
    exit 1
    ;;
esac
