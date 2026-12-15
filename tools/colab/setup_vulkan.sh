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
# all userspace GL/Vulkan pieces of this exact driver version (same-version files: harmless to add)
for p in nvx/libGLX_nvidia.so.$V nvx/libEGL_nvidia.so.$V nvx/libnvidia-*.so.$V; do
  [ -f "$p" ] && [ ! -e "$L/$(basename "$p")" ] && cp "$p" "$L/"
done
ln -sf "$L/libGLX_nvidia.so.$V" "$L/libGLX_nvidia.so.0"
[ -f "$L/libEGL_nvidia.so.$V" ] && ln -sf "$L/libEGL_nvidia.so.$V" "$L/libEGL_nvidia.so.0"
mkdir -p /usr/share/glvnd/egl_vendor.d /usr/share/vulkan/icd.d
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
ldconfig 2>/dev/null || true
API=$(grep -o '"api_version" *: *"[^"]*"' nvx/nvidia_icd.json* 2>/dev/null | head -1 | sed 's/.*: *"//;s/"//')
# absolute paths (Colab's LD_LIBRARY_PATH could otherwise shadow a bare soname); GLX first, then EGL (headless)
for lib in "$L/libGLX_nvidia.so.$V" "$L/libEGL_nvidia.so.$V"; do
  [ -f "$lib" ] || continue
  printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"%s"}}\n' "$lib" "${API:-1.3.0}" \
    > /usr/share/vulkan/icd.d/nvidia_icd.json
  if vulkaninfo --summary 2>/dev/null | grep -i 'deviceName'; then echo "Vulkan OK via $(basename "$lib")"; exit 0; fi
  echo "not via $(basename "$lib")"
done
echo "Vulkan still not working. Diagnostics:"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"; ls /dev/nvidia* 2>/dev/null | tr '\n' ' '; echo
echo "failed loads during init:"
LD_DEBUG=libs vulkaninfo --summary 2>&1 | grep -iE 'cannot open|error|not found' | grep -v 'search path' | sort -u | head -20
VK_LOADER_DEBUG=error,driver vulkaninfo --summary 2>&1 | grep -E 'ERROR|negotiat' | sort -u | head -10
exit 1