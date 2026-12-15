#!/usr/bin/env bash
# Give a Colab (or any headless Linux + NVIDIA) machine a working Vulkan driver for wgpu.
# Colab ships the NVIDIA kernel driver and CUDA libs but not the Vulkan userspace part, so we take the
# exact-version userspace libraries out of NVIDIA's installer (no kernel module, nothing else installed).
set -euo pipefail
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)  driver $V"
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update >/dev/null 2>&1 || echo "(apt update had errors; continuing)"
apt-get -qq install -y libvulkan1 vulkan-tools >/dev/null
if vulkaninfo --summary 2>/dev/null | grep -qi 'NVIDIA'; then echo "Vulkan already OK"; exit 0; fi

L=/usr/lib/x86_64-linux-gnu
cd /tmp
if [ ! -d nvx ]; then
  for u in "https://us.download.nvidia.com/tesla/$V/NVIDIA-Linux-x86_64-$V.run" \
           "https://download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run"; do
    if wget -q -O nv.run "$u"; then echo "got $u"; break; fi
  done
  [ -s nv.run ] || { echo "could not download the NVIDIA $V installer"; exit 1; }
  sh nv.run --extract-only --target nvx >/dev/null
fi
for f in libGLX_nvidia libnvidia-glcore libnvidia-glvkspirv libnvidia-tls libnvidia-gpucomp libnvidia-rtcore; do
  [ -f "nvx/$f.so.$V" ] && cp -f "nvx/$f.so.$V" "$L/"
done
ln -sf "$L/libGLX_nvidia.so.$V" "$L/libGLX_nvidia.so.0"
mkdir -p /usr/share/vulkan/icd.d
if [ -f nvx/nvidia_icd.json.template ]; then
  sed 's/__NV_VK_ICD__/libGLX_nvidia.so.0/' nvx/nvidia_icd.json.template > /usr/share/vulkan/icd.d/nvidia_icd.json
else
  cp -f nvx/nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json
fi
ldconfig
if vulkaninfo --summary 2>/dev/null | grep -i 'deviceName'; then echo "Vulkan OK"; else
  echo "Vulkan still not working:"; vulkaninfo --summary 2>&1 | tail -20; exit 1; fi
