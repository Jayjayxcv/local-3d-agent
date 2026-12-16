"""OpenAI-SDK tool-calling orchestrator supporting Image Model Profiles & sequential VRAM handoff."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import requests
from openai import OpenAI

from orchestrator.tools import TOOLS_SCHEMA, ToolDispatcher
from orchestrator.vram import log_vram
from providers import create_image_provider, create_mesh_provider
from providers.base import (
    ImageModelProfile,
    ImageProvider,
    Mesh3DProvider,
    resolve_llm_api_key,
)

BASE_ORCHESTRATOR_INSTRUCTIONS = """You are a 3D Asset Technical Director orchestrating a local sequential Text -> 2D -> 3D asset pipeline on an 8GB VRAM workstation.

Your workflow is strictly sequential:
1. Craft the 2D image prompt following the Active Image Model Profile guidelines below, while keeping the output optimal for single-object 3D mesh reconstruction:
   - Single isolated object, centered in frame, complete silhouette visible (not cropped).
   - Front-3/4 view angle showing clear depth and geometry.
   - Solid pure white or clean neutral studio background (no scenery, ground clutter, or props).
   - Even, soft studio lighting (avoid harsh shadows or dramatic darkness).
   - Crisp surface detail, no text, no watermarks, no multiple disconnected objects.
2. Call `generate_image` first with your formatted prompt (passing ONLY the prompt string required by the active image model). Do NOT call `generate_3d` in the same turn.
3. Wait for `generate_image` to return `image_path` (ComfyUI VRAM is freed automatically).
4. Call `generate_3d` with that exact `image_path`.
5. Once `generate_3d` completes, summarize the formatted 2D prompt, the saved 2D image path, and the final 3D `.glb` mesh path. If any step returns an error, explain the error clearly without inventing file paths.
"""


@dataclass
class PipelineEvent:
    """Incremental update emitted during streaming pipeline execution."""

    kind: str  # "log" | "image" | "mesh" | "final" | "error" | "done"
    message: str = ""
    image_path: Path | None = None
    mesh_path: Path | None = None
    final_response: str = ""


@dataclass
class PipelineResult:
    """Final aggregated outcome from a synchronous pipeline run."""

    user_prompt: str
    final_response: str
    image_path: Path | None = None
    mesh_path: Path | None = None
    logs: list[str] = field(default_factory=list)
    error: str | None = None


class TechnicalDirectorAgent:
    """Sequential LLM -> ComfyUI (Profile-driven) -> 3D Subprocess orchestrator."""

    def __init__(
        self,
        config: dict[str, Any],
        image_provider: ImageProvider | None = None,
        mesh_provider: Mesh3DProvider | None = None,
    ) -> None:
        self.config = config
        self.llm_cfg = config.get("llm", {})
        self.provider_name = str(self.llm_cfg.get("provider", "ollama")).strip().lower()
        self.base_url = str(self.llm_cfg.get("base_url", "http://127.0.0.1:11434/v1")).rstrip("/")
        self.model = str(self.llm_cfg.get("model", "qwen2.5:7b"))
        self.temperature = float(self.llm_cfg.get("temperature", 0.4))
        self.max_tokens = int(self.llm_cfg.get("max_tokens", 1024))
        self.keep_alive = self.llm_cfg.get("keep_alive", 0)
        self.max_steps = int(self.llm_cfg.get("max_steps", 6))
        self.timeout_seconds = int(self.llm_cfg.get("timeout_seconds", 120))

        api_key = resolve_llm_api_key(self.llm_cfg)
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key,
            timeout=self.timeout_seconds,
        )

        self.image_provider = image_provider or create_image_provider(config)
        self.mesh_provider = mesh_provider or create_mesh_provider(config)
        self.default_backend = str(
            config.get("mesh3d", {}).get("backend", "trellis")
        ).strip().lower()

    def list_image_profiles(self) -> list[str]:
        """Return available image model profile names."""
        if hasattr(self.image_provider, "list_profiles"):
            return self.image_provider.list_profiles()
        return []

    def get_active_profile(self, profile_name: str | None = None) -> ImageModelProfile | None:
        """Return the requested or active ImageModelProfile if supported by the image provider."""
        if hasattr(self.image_provider, "get_profile"):
            return self.image_provider.get_profile(profile_name)
        return None

    def set_active_profile(self, profile_name: str) -> ImageModelProfile | None:
        """Switch the active image model profile on the underlying image provider."""
        if hasattr(self.image_provider, "set_active_profile"):
            return self.image_provider.set_active_profile(profile_name)
        return None

    def build_system_prompt(self, profile_name: str | None = None) -> str:
        """Build the Technical Director system prompt merged with the active profile's prompt file."""
        profile = self.get_active_profile(profile_name)
        if profile is None:
            return BASE_ORCHESTRATOR_INSTRUCTIONS

        profile_instructions = profile.load_system_prompt()
        if not profile_instructions:
            return BASE_ORCHESTRATOR_INSTRUCTIONS

        return (
            f"{BASE_ORCHESTRATOR_INSTRUCTIONS}\n"
            f"=== ACTIVE IMAGE MODEL PROFILE: {profile.name} ===\n"
            f"{profile_instructions}"
        )

    def _build_completion_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        if self.provider_name == "ollama":
            keep_alive_val = 0 if self.keep_alive is None else self.keep_alive
            kwargs["extra_body"] = {"keep_alive": keep_alive_val}

        return kwargs

    def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        emit: Callable[[str], None] | None = None,
    ) -> str:
        """Send a direct chat completion request (enforcing keep_alive=0 for Ollama)."""
        full_messages: list[dict[str, Any]] = []
        if system_prompt and system_prompt.strip():
            full_messages.append({"role": "system", "content": system_prompt.strip()})
        full_messages.extend(messages)

        log_vram("LLM Chat", "BEFORE", emit=emit)
        try:
            kwargs = self._build_completion_kwargs(
                messages=full_messages,
                tools=None,
                temperature=temperature,
            )
            response = self.client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return content.strip()
        finally:
            log_vram("LLM Chat", "AFTER_KEEP_ALIVE_0", emit=emit)

    def health_check(self) -> tuple[bool, str]:
        """Check LLM endpoint reachability and verify configured model availability."""
        try:
            if self.provider_name == "ollama":
                root_url = self.base_url.removesuffix("/v1")
                resp = requests.get(f"{root_url}/api/tags", timeout=5)
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(
                    m == self.model or m.startswith(f"{self.model}:")
                    for m in models
                ):
                    return True, f"Ollama reachable; model '{self.model}' available"
                return (
                    False,
                    f"Ollama reachable, but model '{self.model}' not pulled yet "
                    f"(found: {', '.join(models) or 'none'}). Run: ollama pull {self.model}",
                )

            models_resp = self.client.models.list()
            available = [m.id for m in getattr(models_resp, "data", [])]
            return True, f"LLM API reachable ({len(available)} models listed)"
        except Exception as exc:
            return False, f"LLM endpoint unreachable at {self.base_url}: {exc}"

    def _run_loop(
        self,
        user_prompt: str,
        backend: str | None,
        seed: int | None,
        profile_name: str | None,
        input_images: list[Path | str] | None,
        enable_upsampler: bool | None,
        emit_event: Callable[[PipelineEvent], None],
    ) -> None:
        def emit_log(line: str) -> None:
            emit_event(PipelineEvent(kind="log", message=line))

        ref_images = [Path(p) for p in (input_images or []) if str(p).strip()]
        profile = self.get_active_profile(profile_name)

        if profile is not None:
            mode = profile.select_workflow_mode(len(ref_images))
            # Validate early before spending LLM tokens that the profile supports this mode
            profile.get_workflow_path(mode)
            resolved_upsampler = (
                profile.enable_upsampler
                if enable_upsampler is None
                else bool(enable_upsampler)
            )
            emit_log(
                f"[Profile] Active='{profile.name}' | mode={mode} ({len(ref_images)} ref image(s)) | "
                f"enable_upsampler={resolved_upsampler} | prompt_file={profile.system_prompt_file}"
            )
        else:
            mode = "t2i"

        system_prompt = self.build_system_prompt(profile_name=profile_name)

        user_context = user_prompt
        if ref_images:
            names = ", ".join(p.name for p in ref_images)
            user_context = (
                f"[Workflow Mode: {mode} | Attached Reference Images ({len(ref_images)}): {names}]\n"
                f"{user_prompt}"
            )

        dispatcher = ToolDispatcher(
            image_provider=self.image_provider,
            mesh_provider=self.mesh_provider,
            default_backend=self.default_backend,
            forced_backend=backend,
            forced_seed=seed,
            profile_name=profile_name,
            input_images=ref_images,
            enable_upsampler=enable_upsampler,
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_context},
        ]

        final_text = ""

        for step in range(1, self.max_steps + 1):
            emit_log(f"--- Agent Step {step}/{self.max_steps} (model={self.model}) ---")
            log_vram("LLM", "BEFORE", emit=emit_log)
            try:
                kwargs = self._build_completion_kwargs(
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                )
                response = self.client.chat.completions.create(**kwargs)
            finally:
                log_vram("LLM", "AFTER_KEEP_ALIVE_0", emit=emit_log)

            choice = response.choices[0].message
            assistant_content = choice.content or ""
            tool_calls = choice.tool_calls or []

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_content,
            }
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_msg)

            if assistant_content.strip():
                emit_log(f"[LLM] {assistant_content.strip()}")

            if not tool_calls:
                final_text = assistant_content.strip()
                break

            for tc in tool_calls:
                tool_name = tc.function.name
                emit_log(f"[Tool Call] {tool_name}({tc.function.arguments})")

                result = dispatcher.dispatch(
                    tool_name=tool_name,
                    raw_arguments=tc.function.arguments,
                    emit=emit_log,
                    on_image_ready=lambda p: emit_event(
                        PipelineEvent(
                            kind="image",
                            message=f"2D image ready: {p}",
                            image_path=p,
                        )
                    ),
                    on_mesh_ready=lambda p: emit_event(
                        PipelineEvent(
                            kind="mesh",
                            message=f"3D GLB mesh ready: {p}",
                            mesh_path=p,
                        )
                    ),
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
        else:
            final_text = (
                f"Reached max_steps={self.max_steps} before the LLM finalized its reply."
            )
            emit_log(f"[Warning] {final_text}")

        emit_event(
            PipelineEvent(
                kind="final",
                message="Pipeline finished.",
                image_path=dispatcher.last_image_path,
                mesh_path=dispatcher.last_mesh_path,
                final_response=final_text,
            )
        )

    def stream_pipeline(
        self,
        user_prompt: str,
        backend: str | None = None,
        seed: int | None = None,
        profile_name: str | None = None,
        input_images: list[Path | str] | None = None,
        enable_upsampler: bool | None = None,
    ) -> Iterator[PipelineEvent]:
        """Stream live pipeline events (`log`, `image`, `mesh`, `final`, `error`, `done`)."""
        event_queue: queue.Queue[PipelineEvent] = queue.Queue()

        def _worker() -> None:
            try:
                self._run_loop(
                    user_prompt=user_prompt,
                    backend=backend,
                    seed=seed,
                    profile_name=profile_name,
                    input_images=input_images,
                    enable_upsampler=enable_upsampler,
                    emit_event=event_queue.put,
                )
            except Exception as exc:
                event_queue.put(
                    PipelineEvent(
                        kind="error",
                        message=f"Pipeline failed: {exc}",
                    )
                )
            finally:
                event_queue.put(PipelineEvent(kind="done"))

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        while True:
            event = event_queue.get()
            yield event
            if event.kind == "done":
                break

    def run(
        self,
        user_prompt: str,
        backend: str | None = None,
        seed: int | None = None,
        profile_name: str | None = None,
        input_images: list[Path | str] | None = None,
        enable_upsampler: bool | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> PipelineResult:
        """Run the full sequential pipeline synchronously and return aggregated results."""
        result = PipelineResult(user_prompt=user_prompt, final_response="")
        for event in self.stream_pipeline(
            user_prompt=user_prompt,
            backend=backend,
            seed=seed,
            profile_name=profile_name,
            input_images=input_images,
            enable_upsampler=enable_upsampler,
        ):
            if event.kind == "log":
                result.logs.append(event.message)
                if on_log is not None:
                    on_log(event.message)
            elif event.kind == "image" and event.image_path is not None:
                result.image_path = event.image_path
            elif event.kind == "mesh" and event.mesh_path is not None:
                result.mesh_path = event.mesh_path
            elif event.kind == "final":
                result.final_response = event.final_response
                if event.image_path is not None:
                    result.image_path = event.image_path
                if event.mesh_path is not None:
                    result.mesh_path = event.mesh_path
            elif event.kind == "error":
                result.error = event.message
                result.logs.append(event.message)
                if on_log is not None:
                    on_log(event.message)

        return result
