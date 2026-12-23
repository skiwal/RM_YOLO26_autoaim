# GPU 无法访问诊断（2026-12-18 21:15）

结论：显卡硬件存在且被 PCI 识别，**不是显卡损坏，也不是驱动没装**——是重启后内核升到 7.0.0-48-generic，而 NVIDIA 的 7.0.0-48 内核模块包没装（只装了旧内核 7.0.0-44 的模块）。

## 证据
- `lspci`：`02:00.0 VGA compatible controller: NVIDIA Corporation TU102 [GeForce RTX 2080 Ti Rev. A] (rev a1)`（另有 02:00.1-02:00.3 的音频/USB/串口设备）。
- `nvidia-smi`：NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
- `/dev/nvidia*` 不存在；`lsmod | grep nvidia` 只有 i2c_nvidia_gpu；`/proc/driver/nvidia/version` 不存在。
- `modinfo nvidia` → Module nvidia not found；`modprobe nvidia` → FATAL: Module nvidia not found in directory /lib/modules/7.0.0-48-generic.
- `uname -r` = 7.0.0-48-generic（uptime 20:21 起，重启后）；`/lib/modules/7.0.0-44-generic/kernel/nvidia-580-open/nvidia.ko` 存在，而 7.0.0-48-generic 下没有 nvidia 模块。
- `dpkg -l | grep nvidia.*7.0.0-48`：无；`apt-cache policy linux-modules-nvidia-580-open-7.0.0-48-generic`：已安装无，候选 7.0.0-48.48。
- apt history：06:20 unattended-upgrade 装了 linux-image/headers/modules 7.0.0-48 并升级 hwe 元包，但 `linux-modules-nvidia-580-open-generic-hwe-26.04` 仍停在 7.0.0-44.44（候选 7.0.0-48.48），未自动升。

## 修复命令（需要 sudo 密码；当前 ubuntu 账户 sudo -n 报 interactive authentication required）
```
sudo apt-get update
sudo apt-get install -y linux-modules-nvidia-580-open-7.0.0-48-generic
sudo modprobe nvidia
nvidia-smi
```
（apt 模拟会把 nvidia 驱动套件从 580.178.04 升到 580.196.07，同时装 7.0.0-48 模块。若 nvidia-smi 仍失败则重启。）
已用非 root 权限下载包确认可获取：/tmp/linux-modules-nvidia-580-open-7.0.0-48-generic_7.0.0-48.48_amd64.deb （7,983,766 B）。

## 21:59 复查：修复成功
安装 linux-modules-nvidia-580-open-7.0.0-48-generic 后：nvidia-smi 正常，Driver 580.196.07 / CUDA 13.0，NVIDIA GeForce RTX 2080 Ti（22528 MiB）识别；/dev/nvidia* 出现，nvidia/uvm/modeset/drm 模块已加载；torch 2.13.0+cu130: cuda_available=True, device_count=1；1024×1024 CUDA matmul 通过。
