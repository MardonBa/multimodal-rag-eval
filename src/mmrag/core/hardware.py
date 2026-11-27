"""Hardware fingerprint recorded with every run and embedding build (DESIGN.md §6.5)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from mmrag.core.hashing import config_hash

Device = Literal["mps", "cuda", "cpu"]


@dataclass(frozen=True)
class HardwareInfo:
    os: str
    cpu: str
    ram_gb: float
    accelerator: str | None
    device: Device
    in_docker: bool
    device_source: str  # "torch" when confirmed by torch, otherwise "heuristic"

    @property
    def fingerprint_hash(self) -> str:
        # device_source is diagnostic, not identity.
        identity = {k: v for k, v in asdict(self).items() if k != "device_source"}
        return config_hash("hardware", "1", identity)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _ram_gb() -> float:
    if platform.system() == "Darwin":
        raw = _run(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            return round(int(raw) / 2**30, 1)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 2**20, 1)
    return 0.0


def _in_docker() -> bool:
    return Path("/.dockerenv").exists() or os.environ.get("MMRAG_IN_DOCKER") == "1"


def _detect_device() -> tuple[Device, str | None, str]:
    """Return (device, accelerator name, source)."""
    try:
        import torch  # pyright: ignore[reportMissingImports]
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None:
        if torch.cuda.is_available():  # pyright: ignore
            return "cuda", str(torch.cuda.get_device_name(0)), "torch"  # pyright: ignore
        if torch.backends.mps.is_available():  # pyright: ignore
            return "mps", "Apple GPU (Metal)", "torch"
        return "cpu", None, "torch"

    if platform.system() == "Darwin" and platform.machine() == "arm64" and not _in_docker():
        return "mps", "Apple GPU (Metal)", "heuristic"
    if shutil.which("nvidia-smi"):
        gpu = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        if gpu:
            return "cuda", gpu.splitlines()[0], "heuristic"
    return "cpu", None, "heuristic"


def detect_hardware() -> HardwareInfo:
    device, accelerator, source = _detect_device()
    return HardwareInfo(
        os=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu=_cpu_name(),
        ram_gb=_ram_gb(),
        accelerator=accelerator,
        device=device,
        in_docker=_in_docker(),
        device_source=source,
    )
