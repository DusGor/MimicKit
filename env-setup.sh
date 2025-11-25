#!/bin/bash

set -e # Exit on first error

ENV_NAME=isaaclab-mimickit
PYTHON_VERSION=3.10

REQUIRED_GLIBC_VERSION="2.34"

echo "[*] Checking GLIBC Requirement as per 'https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html'."
ldd_version=$(ldd --version | head -n1 | grep -oE "[0-9]+\.[0-9]+")

echo "[*] Detected GLIBC version: $ldd_version"

# TODO: Follow container setup with toolkit etc. and check if all these things are installed
# as a pre-requisite (https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)

# Function to compare version numbers
version_ge() {
  # Returns 0 (true) if $1 >= $2
  [ "$(printf '%s\n' "$1" "$2" | sort -V | head -n1)" = "$2" ]
}

if version_ge "$ldd_version" "REQUIRED_GLIBC_VERSION"; then
    echo "✘ glibc version $ldd_version is too old. Require $REQUIRED_GLIBC_VERSION."
    exit 1
else
    echo "✓ glibc version is sufficient."
fi


# Accept terms of service
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r


echo "[*] Installing IsaacLab via pip as per 'https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/isaaclab_pip_installation.html#installing-isaac-lab-through-pip'."

echo "[*] Creating conda environment: $ENV_NAME"
conda create -y -n $ENV_NAME python=$PYTHON_VERSION

echo "[*] Activating environment: $ENV_NAME"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

echo "[*] Adding conda-forge and setting channel priority."
conda config --add channels conda-forge
conda config --set channel_priority strict

echo "[*] Installing pip"
conda install pip -y

# echo "[*] Installing IsaacLab"
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install --upgrade pip 
pip install isaaclab[isaacsim,all]==2.1.0 --extra-index-url https://pypi.nvidia.com

# pip install -r requirements.txt