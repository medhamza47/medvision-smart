#!/usr/bin/env sh
# Prépare wheels/ pour construire l'image ai-inference HORS LIGNE (conteneurs sans accès Internet).
# torch est téléchargé avec curl (pip peut être bloqué par un antivirus sur ce gros fichier) ; même version
# que celle qui a exporté les modèles TorchScript.
set -e
TORCH_VERSION=${TORCH_VERSION:-2.14.1}
mkdir -p wheels
curl -sSL -o "wheels/torch-${TORCH_VERSION}+cpu-cp311-cp311-manylinux_2_28_x86_64.whl" \
  "https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl"
python -m pip download --dest wheels --only-binary=:all: --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 \
  --python-version 3.11 --implementation cp -r requirements-runtime.txt \
  filelock "typing-extensions>=4.10" "sympy>=1.13.3" networkx jinja2 fsspec setuptools
