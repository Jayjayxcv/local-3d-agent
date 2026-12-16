"""VRAM monitoring helpers backed by nvidia-smi."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VRAMSnapshot:
    """Point-in-time GPU VRAM reading from nvidia-smi."""

    available: bool
    gpu_name: str = "Unknown GPU"
    used_mb: int = 0
    free_mb: int = 0
    total_mb: int = 0
    error: str | None = None

    def format_short(self) -> str:
        """Return a concise human-readable VRAM string."""
        if not self.available:
            return f"nvidia-smi unavailable ({self.error or 'unknown error'})"
        return (
            f"{self.gpu_name}: {self.used_mb} MB used / "
            f"{self.free_mb} MB free ({self.total_mb} MB total)"
        )


def get_vram_snapshot(timeout_seconds: int = 5) -> VRAMSnapshot:
    """Query `nvidia-smi` for GPU name and used/free/total VRAM in MiB."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return VRAMSnapshot(available=False, error="nvidia-smi not found on PATH")

    cmd = [
        exe,
        "--query-gpu=name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive OS guard
        return VRAMSnapshot(available=False, error=str(exc))

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return VRAMSnapshot(available=False, error=err)

    first_line = (proc.stdout or "").strip().splitlines()
    if not first_line:
        return VRAMSnapshot(available=False, error="empty nvidia-smi output")

    parts = [part.strip() for part in first_line[0].split(",")]
    if len(parts) < 4:
        return VRAMSnapshot(
            available=False,
            error=f"unexpected nvidia-smi format: {first_line[0]}",
        )

    try:
        gpu_name = parts[0]
        used_mb = int(float(parts[1]))
        free_mb = int(float(parts[2]))
        total_mb = int(float(parts[3]))
    except ValueError as exc:
        return VRAMSnapshot(available=False, error=f"parse error: {exc}")

    return VRAMSnapshot(
        available=True,
        gpu_name=gpu_name,
        used_mb=used_mb,
        free_mb=free_mb,
        total_mb=total_mb,
    )


def format_vram_status(
    stage: str,
    phase: str,
    snapshot: VRAMSnapshot | None = None,
) -> str:
    """Format a structured VRAM log line for a pipeline stage and phase."""
    snap = snapshot if snapshot is not None else get_vram_snapshot()
    return f"[VRAM] [{stage} | {phase}] {snap.format_short()}"


def log_vram(
    stage: str,
    phase: str,
    emit: Callable[[str], None] | None = None,
) -> VRAMSnapshot:
    """Capture VRAM usage, log it via Python logging, and optionally emit to a UI callback."""
    snap = get_vram_snapshot()
    line = format_vram_status(stage=stage, phase=phase, snapshot=snap)
    logger.info(line)
    if emit is not None:
        emit(line)
    return snap
