"""ComfyUI 2D image provider supporting Image Model Profiles and mandatory POST /free cleanup."""

from __future__ import annotations

import copy
import json
import mimetypes
import random
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests
import websocket

from providers.base import (
    ImageGenerationResult,
    ImageModelProfile,
    ImageProvider,
    parse_image_profiles,
    resolve_project_path,
)


class ComfyUIImageProvider(ImageProvider):
    """Executes profile-selected ComfyUI API workflows (t2i/i2i/mi2i) and evicts VRAM."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.base_url = str(config.get("base_url", "http://127.0.0.1:8188")).rstrip("/")
        self.output_dir = resolve_project_path(config.get("output_dir", "outputs/images"))
        self.timeout_seconds = int(config.get("timeout_seconds", 300))
        self.unload_after_gen = bool(config.get("unload_after_gen", True))
        self.active_profile_name, self.profiles = parse_image_profiles(config)

    def list_profiles(self) -> list[str]:
        """Return all configured image model profile names."""
        return list(self.profiles.keys())

    def get_profile(self, profile_name: str | None = None) -> ImageModelProfile:
        """Return the requested ImageModelProfile or the active profile."""
        target = profile_name or self.active_profile_name
        if target not in self.profiles:
            raise KeyError(
                f"Unknown image profile '{target}'. Available: {', '.join(self.profiles.keys())}"
            )
        return self.profiles[target]

    def set_active_profile(self, profile_name: str) -> ImageModelProfile:
        """Switch the active image model profile on the fly."""
        profile = self.get_profile(profile_name)
        self.active_profile_name = profile.name
        return profile

    def _build_ws_url(self, client_id: str) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws?clientId={client_id}"

    @staticmethod
    def _load_workflow(workflow_path: Path) -> dict[str, Any]:
        if not workflow_path.exists():
            raise FileNotFoundError(f"ComfyUI workflow JSON not found: {workflow_path}")
        with workflow_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or ("nodes" in data and "links" in data):
            raise ValueError(
                f"Workflow {workflow_path} must be in ComfyUI API format (not frontend graph JSON)."
            )
        return copy.deepcopy(data)

    def _upload_image(self, local_path: Path) -> str:
        """Upload a local image file to ComfyUI's input directory and return its name."""
        resolved = resolve_project_path(local_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Reference image not found: {resolved}")

        mime_type = mimetypes.guess_type(resolved.name)[0] or "image/png"
        unique_name = f"agent_ref_{uuid.uuid4().hex[:8]}_{resolved.name}"
        with resolved.open("rb") as fh:
            resp = requests.post(
                f"{self.base_url}/upload/image",
                files={"image": (unique_name, fh, mime_type)},
                data={"overwrite": "true", "type": "input"},
                timeout=30,
            )
        resp.raise_for_status()
        payload = resp.json()
        name = payload.get("name") or unique_name
        subfolder = payload.get("subfolder", "")
        return f"{subfolder}/{name}" if subfolder else str(name)

    def _inject_prompt(
        self,
        workflow: dict[str, Any],
        profile: ImageModelProfile,
        prompt: str,
    ) -> None:
        prompt_target_id: str | None = None
        if profile.prompt_id in workflow:
            candidate_inputs = workflow[profile.prompt_id].get("inputs", {})
            if isinstance(candidate_inputs, dict) and any(
                key in candidate_inputs for key in ("value", "text", "prompt")
            ):
                prompt_target_id = profile.prompt_id

        if prompt_target_id is None:
            for node in workflow.values():
                if not isinstance(node, dict):
                    continue
                pos_link = node.get("inputs", {}).get("positive")
                if isinstance(pos_link, list) and pos_link and str(pos_link[0]) in workflow:
                    prompt_target_id = str(pos_link[0])
                    break

        if prompt_target_id is None:
            for nid, node in workflow.items():
                if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode":
                    prompt_target_id = str(nid)
                    break

        if prompt_target_id is None or prompt_target_id not in workflow:
            raise KeyError(
                f"Could not locate prompt node '{profile.prompt_id}' in workflow."
            )

        prompt_inputs = workflow[prompt_target_id].setdefault("inputs", {})
        if "value" in prompt_inputs:
            prompt_inputs["value"] = prompt
        elif "text" in prompt_inputs:
            prompt_inputs["text"] = prompt
        elif "prompt" in prompt_inputs:
            prompt_inputs["prompt"] = prompt
        else:
            prompt_inputs["text"] = prompt

    def _inject_seed(
        self,
        workflow: dict[str, Any],
        profile: ImageModelProfile,
        seed: int,
    ) -> None:
        seed_target_id: str | None = None
        if profile.sampler_id in workflow:
            candidate_inputs = workflow[profile.sampler_id].get("inputs", {})
            if isinstance(candidate_inputs, dict) and (
                "seed" in candidate_inputs or "noise_seed" in candidate_inputs
            ):
                seed_target_id = profile.sampler_id

        if seed_target_id is None:
            for nid, node in workflow.items():
                if not isinstance(node, dict):
                    continue
                if node.get("class_type") in {"KSampler", "KSamplerAdvanced", "RandomNoise"}:
                    seed_target_id = str(nid)
                    break

        if seed_target_id is not None and seed_target_id in workflow:
            seed_inputs = workflow[seed_target_id].setdefault("inputs", {})
            if "noise_seed" in seed_inputs:
                seed_inputs["noise_seed"] = seed
            else:
                seed_inputs["seed"] = seed

    @staticmethod
    def _prune_unreachable_nodes(workflow: dict[str, Any], root_id: str) -> None:
        """Remove nodes not reachable backwards from `root_id` (e.g., disabled upsampler branch)."""
        if root_id not in workflow:
            return
        visited: set[str] = set()
        stack: list[str] = [root_id]
        while stack:
            nid = stack.pop()
            if nid in visited or nid not in workflow:
                continue
            visited.add(nid)
            node = workflow[nid]
            if not isinstance(node, dict):
                continue
            for val in (node.get("inputs") or {}).values():
                if isinstance(val, list) and val:
                    src_id = str(val[0])
                    if src_id in workflow and src_id not in visited:
                        stack.append(src_id)

        for nid in list(workflow.keys()):
            if nid not in visited:
                workflow.pop(nid, None)

    def _inject_upsampler_toggle(
        self,
        workflow: dict[str, Any],
        profile: ImageModelProfile,
        enable_upsampler: bool,
    ) -> None:
        toggle_id = profile.upsampler_toggle_id
        if not toggle_id or toggle_id not in workflow:
            return
        inputs = workflow[toggle_id].setdefault("inputs", {})
        for field_name in ("switch", "enable", "enabled", "value"):
            if field_name in inputs:
                inputs[field_name] = bool(enable_upsampler)
                break
        else:
            inputs["switch"] = bool(enable_upsampler)

        # If upsampler is disabled and toggle is a switch with an `on_false` link,
        # bypass the switch and prune the unused `on_true` branch so ComfyUI does not
        # fail validation when the optional 9B upsampler checkpoint isn't downloaded.
        if not enable_upsampler and isinstance(inputs.get("on_false"), list):
            on_false_link = inputs["on_false"]
            for node in workflow.values():
                if not isinstance(node, dict):
                    continue
                node_inputs = node.get("inputs") or {}
                for key, val in list(node_inputs.items()):
                    if isinstance(val, list) and val and str(val[0]) == toggle_id:
                        node_inputs[key] = list(on_false_link)
            self._prune_unreachable_nodes(workflow, profile.save_id)

    def _inject_input_images(
        self,
        workflow: dict[str, Any],
        profile: ImageModelProfile,
        uploaded_names: list[str],
    ) -> None:
        if not uploaded_names:
            return

        # Resolve ordered LoadImage node IDs
        load_ids = [nid for nid in profile.image_input_ids if nid in workflow]
        if not load_ids:
            load_ids = sorted(
                (
                    str(nid)
                    for nid, node in workflow.items()
                    if isinstance(node, dict) and node.get("class_type") == "LoadImage"
                ),
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )

        if not load_ids:
            raise KeyError("No LoadImage nodes found in workflow for i2i/mi2i execution.")
        if len(uploaded_names) > len(load_ids):
            raise ValueError(
                f"Workflow supports at most {len(load_ids)} input image(s), "
                f"but {len(uploaded_names)} were provided."
            )

        for idx, comfy_filename in enumerate(uploaded_names):
            nid = load_ids[idx]
            workflow[nid].setdefault("inputs", {})["image"] = comfy_filename

        # Trim any unused LoadImage nodes and references (e.g., 2 images in a 4-slot mi2i workflow)
        unused_ids = set(load_ids[len(uploaded_names) :])
        if unused_ids:
            for unused_id in unused_ids:
                workflow.pop(unused_id, None)
            for node in workflow.values():
                if not isinstance(node, dict):
                    continue
                inputs = node.get("inputs", {})
                keys_to_drop = [
                    key
                    for key, val in inputs.items()
                    if isinstance(val, list) and val and str(val[0]) in unused_ids
                ]
                for key in keys_to_drop:
                    inputs.pop(key, None)

    def _queue_prompt(self, workflow: dict[str, Any], client_id: str) -> str:
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(
                f"ComfyUI /prompt failed ({resp.status_code}): {resp.text.strip()}"
            )
        payload = resp.json()
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {payload}")
        return str(prompt_id)

    def _wait_for_completion(
        self,
        ws: websocket.WebSocket,
        prompt_id: str,
        emit: Callable[[str], None] | None,
    ) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        ws.settimeout(2.0)

        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"ComfyUI generation timed out after {self.timeout_seconds}s"
                )
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue

            if isinstance(raw, bytes):
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            data = msg.get("data") or {}
            msg_prompt_id = data.get("prompt_id")

            if msg_prompt_id and msg_prompt_id != prompt_id:
                continue

            if msg_type == "progress":
                value = data.get("value", 0)
                maximum = data.get("max", 0)
                if emit and maximum:
                    pct = int((value / maximum) * 100)
                    emit(f"ComfyUI sampling step {value}/{maximum} ({pct}%)")
            elif msg_type == "executing":
                node_id = data.get("node")
                if node_id is None and msg_prompt_id == prompt_id:
                    if emit:
                        emit("ComfyUI execution finished; retrieving output image...")
                    return
                if emit and node_id is not None:
                    emit(f"ComfyUI executing node {node_id}...")
            elif msg_type == "execution_error":
                err_msg = data.get("exception_message") or json.dumps(data)
                raise RuntimeError(f"ComfyUI execution error: {err_msg}")

    def _download_output_image(
        self,
        prompt_id: str,
        save_node_id: str,
        target_dir: Path,
        seed: int,
        profile_name: str,
        mode: str,
    ) -> Path:
        hist_resp = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
        hist_resp.raise_for_status()
        history = hist_resp.json()
        entry = history.get(prompt_id)
        if not entry:
            raise RuntimeError(f"No ComfyUI history found for prompt_id={prompt_id}")

        outputs = entry.get("outputs", {})
        image_info: dict[str, Any] | None = None

        if save_node_id in outputs and outputs[save_node_id].get("images"):
            image_info = outputs[save_node_id]["images"][0]
        else:
            for node_output in outputs.values():
                images = node_output.get("images")
                if images:
                    image_info = images[0]
                    break

        if not image_info:
            raise RuntimeError(f"ComfyUI produced no output images for prompt_id={prompt_id}")

        params = {
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        }
        img_resp = requests.get(f"{self.base_url}/view", params=params, timeout=60)
        img_resp.raise_for_status()

        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = Path(image_info["filename"]).suffix or ".png"
        out_path = target_dir / f"img_{profile_name}_{mode}_{timestamp}_{seed}{ext}"
        out_path.write_bytes(img_resp.content)
        return out_path

    def unload(self) -> None:
        """Mandatory VRAM eviction call: POST /free with unload_models + free_memory."""
        resp = requests.post(
            f"{self.base_url}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=15,
        )
        resp.raise_for_status()

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        input_images: list[Path | str] | None = None,
        profile_name: str | None = None,
        enable_upsampler: bool | None = None,
        output_dir: Path | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> ImageGenerationResult:
        """Generate a 2D image using the active profile + input image count and free VRAM."""
        profile = self.get_profile(profile_name)
        ref_paths = [Path(p) for p in (input_images or []) if str(p).strip()]
        mode = profile.select_workflow_mode(len(ref_paths))
        workflow_path = profile.get_workflow_path(mode)

        resolved_seed = seed if seed is not None else random.randint(1, 2**31 - 1)
        resolved_upsampler = (
            profile.enable_upsampler
            if enable_upsampler is None
            else bool(enable_upsampler)
        )
        target_dir = resolve_project_path(output_dir) if output_dir else self.output_dir

        workflow = self._load_workflow(workflow_path)
        self._inject_prompt(workflow, profile=profile, prompt=prompt)
        self._inject_seed(workflow, profile=profile, seed=resolved_seed)
        self._inject_upsampler_toggle(
            workflow,
            profile=profile,
            enable_upsampler=resolved_upsampler,
        )

        if ref_paths:
            if progress_callback:
                progress_callback(
                    f"Uploading {len(ref_paths)} reference image(s) to ComfyUI ({mode})..."
                )
            uploaded_names = [self._upload_image(p) for p in ref_paths]
            self._inject_input_images(workflow, profile=profile, uploaded_names=uploaded_names)

        client_id = str(uuid.uuid4())
        ws_url = self._build_ws_url(client_id)
        ws: websocket.WebSocket | None = None
        gen_succeeded = False

        try:
            if progress_callback:
                progress_callback(
                    f"Profile '{profile.name}' | mode={mode} | "
                    f"enable_upsampler={resolved_upsampler} | workflow={workflow_path.name}"
                )
                progress_callback(f"Connecting to ComfyUI WebSocket ({self.base_url})...")
            ws = websocket.create_connection(ws_url, timeout=15)

            if progress_callback:
                progress_callback(f"Queueing ComfyUI workflow (seed={resolved_seed})...")
            prompt_id = self._queue_prompt(workflow, client_id)

            self._wait_for_completion(ws, prompt_id, progress_callback)
            image_path = self._download_output_image(
                prompt_id=prompt_id,
                save_node_id=profile.save_id,
                target_dir=target_dir,
                seed=resolved_seed,
                profile_name=profile.name,
                mode=mode,
            )
            gen_succeeded = True

            return ImageGenerationResult(
                image_path=image_path,
                prompt=prompt,
                seed=resolved_seed,
                metadata={
                    "prompt_id": prompt_id,
                    "provider": "comfyui",
                    "profile": profile.name,
                    "mode": mode,
                    "enable_upsampler": resolved_upsampler,
                    "workflow": str(workflow_path),
                },
            )
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

            if self.unload_after_gen:
                try:
                    if progress_callback:
                        progress_callback("Calling ComfyUI POST /free to evict models and VRAM...")
                    self.unload()
                    if progress_callback:
                        progress_callback("ComfyUI VRAM eviction completed.")
                except Exception as free_exc:
                    if gen_succeeded:
                        raise RuntimeError(
                            f"Image saved, but ComfyUI POST /free failed: {free_exc}"
                        ) from free_exc
                    if progress_callback:
                        progress_callback(f"Warning: ComfyUI POST /free failed: {free_exc}")

    def health_check(self) -> tuple[bool, str]:
        """Verify ComfyUI HTTP server reachability via /system_stats."""
        try:
            resp = requests.get(f"{self.base_url}/system_stats", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            devices = data.get("devices", [])
            profile = self.get_profile()
            if devices:
                dev = devices[0]
                return (
                    True,
                    f"ComfyUI reachable ({dev.get('name', 'GPU')}); active profile='{profile.name}'",
                )
            return True, f"ComfyUI reachable at {self.base_url}; active profile='{profile.name}'"
        except Exception as exc:
            return False, f"ComfyUI unreachable at {self.base_url}: {exc}"
