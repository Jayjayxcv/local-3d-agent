"""Isolated subprocess 3D mesh provider with strict timeout and process-tree cleanup."""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from providers.base import Mesh3DProvider, Mesh3DResult, resolve_project_path


class SubprocessMesh3DProvider(Mesh3DProvider):
    """Runs 3D generation inside `D:\\LocalAI\\runtimes\\3d-venv` so OS exit frees 100% VRAM."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.backend = str(config.get("backend", "trellis")).strip().lower()
        self.python_executable = Path(
            str(config.get("python_executable", r"D:\LocalAI\runtimes\3d-venv\Scripts\python.exe"))
        )
        self.worker_script = resolve_project_path(
            config.get("worker_script", "scripts/run_3d_worker.py")
        )
        self.output_dir = resolve_project_path(config.get("output_dir", "outputs/meshes"))
        self.timeout_seconds = int(config.get("timeout_seconds", 600))
        self.hf_home = str(config.get("hf_home", r"D:\LocalAI\models\huggingface"))
        self.pytorch_cuda_alloc_conf = str(
            config.get("pytorch_cuda_alloc_conf", "expandable_segments:True")
        )
        self.low_vram = bool(config.get("low_vram", True))

    def _terminate_process_tree(self, proc: subprocess.Popen[str]) -> None:
        """Forcefully terminate the worker process and any CUDA child processes."""
        if proc.poll() is not None:
            return
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except Exception:
                pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def generate(
        self,
        image_path: Path,
        output_dir: Path | None = None,
        backend: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> Mesh3DResult:
        """Spawn the isolated 3D worker subprocess and wait for `.glb` export."""
        src_image = resolve_project_path(image_path)
        if not src_image.exists():
            raise FileNotFoundError(f"Input image for 3D generation not found: {src_image}")

        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"3D venv Python executable not found: {self.python_executable}. "
                "Follow setup/SETUP.md to create D:\\LocalAI\\runtimes\\3d-venv."
            )

        if not self.worker_script.exists():
            raise FileNotFoundError(f"3D worker script not found: {self.worker_script}")

        selected_backend = (backend or self.backend).strip().lower()
        target_dir = resolve_project_path(output_dir) if output_dir else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_glb = target_dir / f"mesh_{timestamp}_{selected_backend}.glb"

        cmd = [
            str(self.python_executable),
            str(self.worker_script),
            "--input",
            str(src_image),
            "--output",
            str(out_glb),
            "--backend",
            selected_backend,
        ]
        if self.low_vram:
            cmd.append("--low-vram")

        env = os.environ.copy()
        env["HF_HOME"] = self.hf_home
        env["HUGGINGFACE_HUB_CACHE"] = str(Path(self.hf_home) / "hub")
        env["HY3DGEN_MODELS"] = str(Path(self.hf_home).parent / "hy3dgen")
        env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = self.pytorch_cuda_alloc_conf
        env["PYTHONUNBUFFERED"] = "1"

        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        start_time = time.monotonic()

        if progress_callback:
            progress_callback(
                f"Launching isolated 3D subprocess ({selected_backend}) -> {out_glb.name}"
            )

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )

        output_queue: queue.Queue[str | None] = queue.Queue()
        collected_lines: list[str] = []

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    output_queue.put(line.rstrip("\r\n"))
            finally:
                output_queue.put(None)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        stream_done = False
        try:
            deadline = start_time + self.timeout_seconds
            while not stream_done or proc.poll() is None:
                if time.monotonic() > deadline:
                    self._terminate_process_tree(proc)
                    raise TimeoutError(
                        f"3D worker subprocess ({selected_backend}) timed out after "
                        f"{self.timeout_seconds}s and was terminated."
                    )

                try:
                    item = output_queue.get(timeout=0.5)
                except queue.Empty:
                    if stream_done and proc.poll() is not None:
                        break
                    continue

                if item is None:
                    stream_done = True
                    continue

                collected_lines.append(item)
                if progress_callback and item:
                    progress_callback(f"[3D Worker] {item}")

            return_code = proc.wait(timeout=10)
        except Exception:
            self._terminate_process_tree(proc)
            raise

        duration = round(time.monotonic() - start_time, 2)
        if return_code != 0:
            tail = "\n".join(collected_lines[-15:])
            raise RuntimeError(
                f"3D worker exited with code {return_code} ({selected_backend}).\n"
                f"Recent worker output:\n{tail}"
            )

        if not out_glb.exists() or out_glb.stat().st_size == 0:
            raise RuntimeError(
                f"3D worker finished cleanly but expected GLB was not created: {out_glb}"
            )

        return Mesh3DResult(
            mesh_path=out_glb,
            source_image=src_image,
            backend=selected_backend,
            duration_seconds=duration,
            metadata={"worker_logs": collected_lines},
        )

    def health_check(self) -> tuple[bool, str]:
        """Check that the isolated 3D venv Python binary and worker script exist."""
        if not self.python_executable.exists():
            return (
                False,
                f"3D venv Python not found at {self.python_executable}",
            )
        if not self.worker_script.exists():
            return (
                False,
                f"3D worker script not found at {self.worker_script}",
            )
        return (
            True,
            f"3D subprocess ready ({self.backend} via {self.python_executable})",
        )
