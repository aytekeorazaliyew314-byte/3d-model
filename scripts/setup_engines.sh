#!/usr/bin/env bash
set -euo pipefail

TARGET="${1:-trellis}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES_DIR="${REPO_ROOT}/engines_src"
mkdir -p "${ENGINES_DIR}"

echo ">>> Installing core Studio requirements..."
pip install -q --upgrade pip setuptools ninja
pip install -q -r "${REPO_ROOT}/requirements.txt"

install_trellis() {
  echo ">>> Setting up Microsoft TRELLIS..."
  if [ ! -d "${ENGINES_DIR}/TRELLIS" ]; then
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git "${ENGINES_DIR}/TRELLIS"
  fi
  pip install -q xformers pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy rembg onnxruntime utils3d
  pip install -q "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" || true
  pip install -q spconv-cu121 || pip install -q spconv-cu120 || true
  # Kaolin / nvdiffrast / diff-gaussian-rasterization fallbacks for Colab/Kaggle CUDA
  pip install -q kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html || true
  pip install -q "git+https://github.com/NVlabs/nvdiffrast.git" --no-build-isolation || true
  echo ">>> Microsoft TRELLIS ready."
}

install_hunyuan() {
  echo ">>> Setting up Tencent Hunyuan3D-2.1..."
  if [ ! -d "${ENGINES_DIR}/Hunyuan3D-2.1" ]; then
    git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git "${ENGINES_DIR}/Hunyuan3D-2.1"
  fi
  pip install -q pybind11 transformers diffusers accelerate huggingface-hub safetensors trimesh omegaconf einops pymeshlab
  if [ -d "${ENGINES_DIR}/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer" ]; then
    (cd "${ENGINES_DIR}/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer" && pip install -q -e . --no-build-isolation) || true
  fi
  mkdir -p "${ENGINES_DIR}/Hunyuan3D-2.1/hy3dpaint/ckpt"
  if [ ! -f "${ENGINES_DIR}/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" ]; then
    wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
      -O "${ENGINES_DIR}/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" || true
  fi
  echo ">>> Hunyuan3D-2.1 ready."
}

install_triposg() {
  echo ">>> Setting up VAST-AI TripoSG..."
  if [ ! -d "${ENGINES_DIR}/TripoSG" ]; then
    git clone https://github.com/VAST-AI-Research/TripoSG.git "${ENGINES_DIR}/TripoSG"
  fi
  pip install -q -r "${ENGINES_DIR}/TripoSG/requirements.txt" || true
  echo ">>> TripoSG ready."
}

install_triposr() {
  echo ">>> Setting up VAST-AI TripoSR..."
  if [ ! -d "${ENGINES_DIR}/TripoSR" ]; then
    git clone https://github.com/VAST-AI-Research/TripoSR.git "${ENGINES_DIR}/TripoSR"
  fi
  pip install -q -r "${ENGINES_DIR}/TripoSR/requirements.txt" || true
  echo ">>> TripoSR ready."
}

case "${TARGET}" in
  trellis) install_trellis ;;
  hunyuan) install_hunyuan ;;
  triposg) install_triposg ;;
  triposr) install_triposr ;;
  all)
    install_trellis
    install_hunyuan
    install_triposg
    install_triposr
    ;;
  *)
    echo "Usage: bash scripts/setup_engines.sh [trellis|hunyuan|triposg|triposr|all]"
    exit 1
    ;;
esac
