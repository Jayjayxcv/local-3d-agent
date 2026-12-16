"""Standalone 4-tab Gradio browser UI with Image Model Profile switching."""

from __future__ import annotations

import inspect
import queue
import threading
from pathlib import Path
from typing import Any, Iterator

import gradio as gr

from orchestrator.agent import TechnicalDirectorAgent
from orchestrator.vram import get_vram_snapshot, log_vram
from providers import (
    create_image_provider,
    create_mesh_provider,
    load_config,
    resolve_project_path,
)

# Enforce strict sequential GPU execution even across browser tabs
_GPU_LOCK = threading.Lock()


def _parse_optional_seed(seed_text: str | None) -> int | None:
    if seed_text is None:
        return None
    cleaned = str(seed_text).strip()
    if not cleaned:
        return None
    return int(cleaned)


def _normalize_uploaded_files(files: list[Any] | None) -> list[Path]:
    if not files:
        return []
    paths: list[Path] = []
    for item in files:
        raw = getattr(item, "name", item)
        if raw:
            paths.append(Path(str(raw)))
    return paths


def _make_chatbot() -> gr.Chatbot:
    """Create a gr.Chatbot compatible with Gradio 4.44+, 5.x, and 6.x."""
    params = inspect.signature(gr.Chatbot.__init__).parameters
    kwargs: dict[str, Any] = {"label": "LLM Conversation", "height": 420}
    if "type" in params:
        kwargs["type"] = "messages"
    return gr.Chatbot(**kwargs)


def _current_vram_banner() -> str:
    return get_vram_snapshot().format_short()


def build_app(config_path: str | Path | None = None) -> tuple[gr.Blocks, dict[str, Any]]:
    """Construct the 4-tab Gradio application and return (Blocks, config)."""
    config = load_config(config_path)
    image_provider = create_image_provider(config)
    mesh_provider = create_mesh_provider(config)
    agent = TechnicalDirectorAgent(
        config=config,
        image_provider=image_provider,
        mesh_provider=mesh_provider,
    )

    profile_names = agent.list_image_profiles() or ["default"]
    initial_profile = agent.get_active_profile()
    initial_profile_name = initial_profile.name if initial_profile else profile_names[0]
    initial_upsampler = initial_profile.enable_upsampler if initial_profile else False

    def _format_profile_summary(profile_name: str | None = None) -> str:
        prof = agent.get_active_profile(profile_name)
        if prof is None:
            return "Legacy single-workflow mode"
        modes = ", ".join(prof.workflows.keys())
        prompt_name = prof.system_prompt_file.name if prof.system_prompt_file else "none"
        return (
            f"workflows: [{modes}] | prompt: {prompt_name} | "
            f"default upsampler: {prof.enable_upsampler}"
        )

    def on_profile_change(profile_name: str) -> tuple[str, bool, bool]:
        prof = agent.set_active_profile(profile_name)
        upsampler_val = prof.enable_upsampler if prof is not None else False
        return _format_profile_summary(profile_name), upsampler_val, upsampler_val

    default_backend = str(config.get("mesh3d", {}).get("backend", "trellis")).strip().lower()
    if default_backend not in {"trellis", "hunyuan3d"}:
        default_backend = "trellis"

    # ------------------------------------------------------------------
    # Tab 1 Handler: Full Pipeline (Text -> 2D -> 3D)
    # ------------------------------------------------------------------
    def run_full_pipeline(
        user_prompt: str,
        profile_name: str,
        ref_files: list[Any] | None,
        enable_upsampler: bool,
        backend: str,
        seed_input: str,
    ) -> Iterator[tuple[str, str | None, str | None, str, str, str]]:
        prompt_clean = (user_prompt or "").strip()
        if not prompt_clean:
            yield ("Please enter a prompt first.", None, None, "", "", _current_vram_banner())
            return

        try:
            seed = _parse_optional_seed(seed_input)
        except ValueError:
            yield ("Invalid seed: must be an integer or blank.", None, None, "", "", _current_vram_banner())
            return

        if not _GPU_LOCK.acquire(blocking=False):
            yield (
                "Another GPU job is currently running. Sequential execution requires one model at a time.",
                None,
                None,
                "",
                "",
                _current_vram_banner(),
            )
            return

        input_images = _normalize_uploaded_files(ref_files)
        logs: list[str] = []
        image_path_str: str | None = None
        mesh_path_str: str | None = None
        final_summary = ""

        try:
            agent.set_active_profile(profile_name)
            for event in agent.stream_pipeline(
                user_prompt=prompt_clean,
                backend=backend,
                seed=seed,
                profile_name=profile_name,
                input_images=input_images,
                enable_upsampler=enable_upsampler,
            ):
                if event.kind == "log":
                    logs.append(event.message)
                elif event.kind == "image" and event.image_path is not None:
                    image_path_str = str(event.image_path)
                    logs.append(event.message)
                elif event.kind == "mesh" and event.mesh_path is not None:
                    mesh_path_str = str(event.mesh_path)
                    logs.append(event.message)
                elif event.kind == "final":
                    if event.image_path is not None:
                        image_path_str = str(event.image_path)
                    if event.mesh_path is not None:
                        mesh_path_str = str(event.mesh_path)
                    final_summary = event.final_response
                elif event.kind == "error":
                    logs.append(f"[ERROR] {event.message}")
                    final_summary = event.message

                yield (
                    "\n".join(logs),
                    image_path_str,
                    mesh_path_str,
                    mesh_path_str or "",
                    final_summary,
                    _current_vram_banner(),
                )
        finally:
            _GPU_LOCK.release()

    # ------------------------------------------------------------------
    # Tab 2 Handler: LLM Chat Only
    # ------------------------------------------------------------------
    def run_llm_chat(
        user_message: str,
        history: list[dict[str, str]] | None,
        system_prompt: str,
        temperature: float,
    ) -> tuple[str, list[dict[str, str]], str, str]:
        history = list(history or [])
        msg = (user_message or "").strip()
        if not msg:
            return "", history, "", _current_vram_banner()

        if not _GPU_LOCK.acquire(blocking=False):
            return (
                msg,
                history,
                "GPU busy: wait for active 2D/3D task to finish before running LLM.",
                _current_vram_banner(),
            )

        logs: list[str] = []
        try:
            api_messages = [
                {"role": item["role"], "content": str(item["content"])}
                for item in history
                if item.get("role") in {"user", "assistant"}
            ]
            api_messages.append({"role": "user", "content": msg})

            reply = agent.chat(
                messages=api_messages,
                system_prompt=system_prompt,
                temperature=temperature,
                emit=logs.append,
            )
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})
            return "", history, "\n".join(logs), _current_vram_banner()
        except Exception as exc:
            logs.append(f"[ERROR] {exc}")
            return msg, history, "\n".join(logs), _current_vram_banner()
        finally:
            _GPU_LOCK.release()

    # ------------------------------------------------------------------
    # Tab 3 Handler: 2D Image Only (No LLM)
    # ------------------------------------------------------------------
    def run_image_only(
        prompt: str,
        profile_name: str,
        ref_files: list[Any] | None,
        enable_upsampler: bool,
        seed_input: str,
    ) -> Iterator[tuple[str, str | None, str, str]]:
        prompt_clean = (prompt or "").strip()
        if not prompt_clean:
            yield ("Please enter an image prompt.", None, "", _current_vram_banner())
            return

        try:
            seed = _parse_optional_seed(seed_input)
        except ValueError:
            yield ("Invalid seed: must be an integer or blank.", None, "", _current_vram_banner())
            return

        if not _GPU_LOCK.acquire(blocking=False):
            yield (
                "Another GPU job is currently running. Sequential execution requires one model at a time.",
                None,
                "",
                _current_vram_banner(),
            )
            return

        input_images = _normalize_uploaded_files(ref_files)
        msg_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        logs: list[str] = []

        def _worker() -> None:
            log_vram("2D Image Only", "BEFORE", emit=lambda line: msg_queue.put(("log", line)))
            try:
                agent.set_active_profile(profile_name)
                res = image_provider.generate(
                    prompt=prompt_clean,
                    seed=seed,
                    input_images=input_images,
                    profile_name=profile_name,
                    enable_upsampler=enable_upsampler,
                    progress_callback=lambda line: msg_queue.put(("log", line)),
                )
                msg_queue.put(("image", str(res.image_path)))
            except Exception as exc:
                msg_queue.put(("log", f"[ERROR] {exc}"))
            finally:
                log_vram("2D Image Only", "AFTER_FREE", emit=lambda line: msg_queue.put(("log", line)))
                msg_queue.put(("done", None))

        threading.Thread(target=_worker, daemon=True).start()
        img_out: str | None = None

        try:
            while True:
                kind, payload = msg_queue.get()
                if kind == "log":
                    logs.append(str(payload))
                elif kind == "image":
                    img_out = str(payload)
                    logs.append(f"Saved 2D image: {img_out}")
                elif kind == "done":
                    yield ("\n".join(logs), img_out, img_out or "", _current_vram_banner())
                    break
                yield ("\n".join(logs), img_out, img_out or "", _current_vram_banner())
        finally:
            _GPU_LOCK.release()

    # ------------------------------------------------------------------
    # Tab 4 Handler: 3D Mesh Only (Subprocess)
    # ------------------------------------------------------------------
    def run_mesh_only(
        image_file: str | None,
        backend: str,
    ) -> Iterator[tuple[str, str | None, str, str]]:
        if not image_file:
            yield ("Please upload a PNG image first.", None, "", _current_vram_banner())
            return

        if not _GPU_LOCK.acquire(blocking=False):
            yield (
                "Another GPU job is currently running. Sequential execution requires one model at a time.",
                None,
                "",
                _current_vram_banner(),
            )
            return

        msg_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        logs: list[str] = []

        def _worker() -> None:
            log_vram("3D Mesh Only", "BEFORE", emit=lambda line: msg_queue.put(("log", line)))
            try:
                res = mesh_provider.generate(
                    image_path=Path(image_file),
                    backend=backend,
                    progress_callback=lambda line: msg_queue.put(("log", line)),
                )
                msg_queue.put(("mesh", str(res.mesh_path)))
            except Exception as exc:
                msg_queue.put(("log", f"[ERROR] {exc}"))
            finally:
                log_vram("3D Mesh Only", "AFTER_EXIT", emit=lambda line: msg_queue.put(("log", line)))
                msg_queue.put(("done", None))

        threading.Thread(target=_worker, daemon=True).start()
        mesh_out: str | None = None

        try:
            while True:
                kind, payload = msg_queue.get()
                if kind == "log":
                    logs.append(str(payload))
                elif kind == "mesh":
                    mesh_out = str(payload)
                    logs.append(f"Saved 3D GLB: {mesh_out}")
                elif kind == "done":
                    yield ("\n".join(logs), mesh_out, mesh_out or "", _current_vram_banner())
                    break
                yield ("\n".join(logs), mesh_out, mesh_out or "", _current_vram_banner())
        finally:
            _GPU_LOCK.release()

    # ------------------------------------------------------------------
    # Gradio 4-Tab Layout
    # ------------------------------------------------------------------
    with gr.Blocks(title="Local Sequential 3D Pipeline") as demo:
        gr.Markdown(
            "# Local Sequential Multi-Modal 3D Pipeline\n"
            "Strict 8GB VRAM sequential execution: **LLM (`keep_alive=0`) -> ComfyUI (`POST /free`) -> Isolated 3D Subprocess**"
        )

        with gr.Row():
            profile_dropdown = gr.Dropdown(
                label="Image Model Profile",
                choices=profile_names,
                value=initial_profile_name,
                scale=1,
            )
            profile_info = gr.Textbox(
                label="Active Profile Details",
                value=_format_profile_summary(initial_profile_name),
                interactive=False,
                scale=2,
            )
            vram_status = gr.Textbox(
                label="Live GPU VRAM Status",
                value=_current_vram_banner(),
                interactive=False,
                scale=2,
            )
            refresh_vram_btn = gr.Button("Refresh VRAM", scale=1)
            refresh_vram_btn.click(fn=_current_vram_banner, inputs=[], outputs=[vram_status])

        with gr.Tabs():
            # Tab 1: Full Pipeline
            with gr.Tab("1. Full Pipeline (Text -> 2D -> 3D)"):
                with gr.Row():
                    with gr.Column(scale=2):
                        p1_prompt = gr.Textbox(
                            label="Describe the 3D Asset (or Edit Instruction when Reference Images are attached)",
                            placeholder="e.g., A stylized weathered pirate treasure chest with brass locks",
                            lines=3,
                        )
                        p1_ref_images = gr.File(
                            label="Optional Reference Images (0 = t2i, 1 = i2i, 2-4 = mi2i)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        with gr.Row():
                            p1_backend = gr.Dropdown(
                                label="3D Backend",
                                choices=["trellis", "hunyuan3d"],
                                value=default_backend,
                            )
                            p1_seed = gr.Textbox(
                                label="Seed (optional)",
                                placeholder="Random if blank",
                            )
                            p1_upsampler = gr.Checkbox(
                                label="Enable ComfyUI Upsampler",
                                value=initial_upsampler,
                            )
                        p1_run_btn = gr.Button("Run Full Pipeline (Text -> 2D -> 3D)", variant="primary")
                        p1_logs = gr.Textbox(
                            label="Streaming Step & VRAM Log",
                            lines=16,
                            interactive=False,
                        )
                        p1_summary = gr.Textbox(
                            label="Technical Director Summary",
                            lines=4,
                            interactive=False,
                        )

                    with gr.Column(scale=2):
                        p1_image = gr.Image(
                            label="Intermediate 2D Concept (Updates after ComfyUI)",
                            type="filepath",
                            interactive=False,
                            height=320,
                        )
                        p1_model3d = gr.Model3D(
                            label="Final 3D Asset (.glb)",
                            height=360,
                        )
                        p1_glb_path = gr.Textbox(
                            label="Saved .glb File Path",
                            interactive=False,
                        )

                p1_run_btn.click(
                    fn=run_full_pipeline,
                    inputs=[
                        p1_prompt,
                        profile_dropdown,
                        p1_ref_images,
                        p1_upsampler,
                        p1_backend,
                        p1_seed,
                    ],
                    outputs=[p1_logs, p1_image, p1_model3d, p1_glb_path, p1_summary, vram_status],
                )

            # Tab 2: LLM Chat Only
            with gr.Tab("2. LLM Chat Only"):
                p2_system = gr.Textbox(
                    label="System Prompt",
                    value="You are a helpful local AI assistant.",
                    lines=2,
                )
                p2_temp = gr.Slider(
                    label="Temperature",
                    minimum=0.0,
                    maximum=1.5,
                    step=0.05,
                    value=float(config.get("llm", {}).get("temperature", 0.4)),
                )
                p2_chatbot = _make_chatbot()
                with gr.Row():
                    p2_msg = gr.Textbox(
                        label="Message",
                        placeholder="Ask the configured LLM anything (unloads VRAM after every reply)...",
                        scale=4,
                    )
                    p2_send = gr.Button("Send", variant="primary", scale=1)
                    p2_clear = gr.Button("Clear", scale=1)
                p2_logs = gr.Textbox(label="LLM VRAM Log", lines=4, interactive=False)

                p2_send.click(
                    fn=run_llm_chat,
                    inputs=[p2_msg, p2_chatbot, p2_system, p2_temp],
                    outputs=[p2_msg, p2_chatbot, p2_logs, vram_status],
                )
                p2_msg.submit(
                    fn=run_llm_chat,
                    inputs=[p2_msg, p2_chatbot, p2_system, p2_temp],
                    outputs=[p2_msg, p2_chatbot, p2_logs, vram_status],
                )
                p2_clear.click(fn=lambda: ([], ""), inputs=[], outputs=[p2_chatbot, p2_logs])

            # Tab 3: 2D Image Only
            with gr.Tab("3. 2D Image Only"):
                with gr.Row():
                    with gr.Column():
                        p3_prompt = gr.Textbox(
                            label="Direct ComfyUI Prompt (No LLM)",
                            placeholder="single brass lantern, front 3/4 view, pure white background, soft studio lighting",
                            lines=3,
                        )
                        p3_ref_images = gr.File(
                            label="Optional Reference Images (0 = t2i, 1 = i2i, 2-4 = mi2i)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        with gr.Row():
                            p3_seed = gr.Textbox(
                                label="Seed (optional)",
                                placeholder="Random if blank",
                            )
                            p3_upsampler = gr.Checkbox(
                                label="Enable ComfyUI Upsampler",
                                value=initial_upsampler,
                            )
                        p3_btn = gr.Button("Generate 2D Image", variant="primary")
                        p3_logs = gr.Textbox(label="ComfyUI & VRAM Log", lines=14, interactive=False)
                    with gr.Column():
                        p3_image = gr.Image(
                            label="Generated 2D Image",
                            type="filepath",
                            interactive=False,
                            height=420,
                        )
                        p3_path = gr.Textbox(label="Saved Image Path", interactive=False)

                p3_btn.click(
                    fn=run_image_only,
                    inputs=[
                        p3_prompt,
                        profile_dropdown,
                        p3_ref_images,
                        p3_upsampler,
                        p3_seed,
                    ],
                    outputs=[p3_logs, p3_image, p3_path, vram_status],
                )

            # Tab 4: 3D Mesh Only
            with gr.Tab("4. 3D Mesh Only"):
                with gr.Row():
                    with gr.Column():
                        p4_input_img = gr.Image(
                            label="Upload Input PNG Image",
                            type="filepath",
                            height=320,
                        )
                        p4_backend = gr.Dropdown(
                            label="3D Backend",
                            choices=["trellis", "hunyuan3d"],
                            value=default_backend,
                        )
                        p4_btn = gr.Button("Generate 3D Mesh (.glb)", variant="primary")
                        p4_logs = gr.Textbox(
                            label="Subprocess Worker & VRAM Log",
                            lines=12,
                            interactive=False,
                        )
                    with gr.Column():
                        p4_model3d = gr.Model3D(
                            label="Generated 3D Mesh (.glb)",
                            height=420,
                        )
                        p4_glb_path = gr.Textbox(label="Saved .glb File Path", interactive=False)

                p4_btn.click(
                    fn=run_mesh_only,
                    inputs=[p4_input_img, p4_backend],
                    outputs=[p4_logs, p4_model3d, p4_glb_path, vram_status],
                )

        profile_dropdown.change(
            fn=on_profile_change,
            inputs=[profile_dropdown],
            outputs=[profile_info, p1_upsampler, p3_upsampler],
        )

    return demo, config


def launch_ui(config_path: str | Path | None = None) -> None:
    """Build and launch the standalone Gradio server."""
    demo, config = build_app(config_path)
    ui_cfg = config.get("ui", {})
    server_name = str(ui_cfg.get("server_name", "127.0.0.1"))
    server_port = int(ui_cfg.get("server_port", 7860))
    outputs_dir = str(resolve_project_path("outputs"))

    demo.queue().launch(
        server_name=server_name,
        server_port=server_port,
        allowed_paths=[outputs_dir],
    )


if __name__ == "__main__":
    launch_ui()
