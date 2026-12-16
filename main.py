"""CLI entry point and `--check` preflight verifier for the local 3D pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from orchestrator.agent import TechnicalDirectorAgent
from orchestrator.vram import get_vram_snapshot
from providers import (
    create_image_provider,
    create_mesh_provider,
    load_config,
    resolve_project_path,
)


def run_preflight_checks(config_path: str | None = None) -> int:
    """Verify config, profiles, nvidia-smi, Ollama, ComfyUI, 3D venv binary, and output dirs."""
    print("=== Local 3D Agent Preflight Check ===")
    all_ok = True

    def _record(label: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {label}: {detail}")
        if not ok:
            all_ok = False

    try:
        config = load_config(config_path)
        _record("Config", True, "Loaded configuration cleanly")
    except Exception as exc:
        _record("Config", False, str(exc))
        return 1

    # 1. nvidia-smi VRAM check
    vram = get_vram_snapshot()
    _record("GPU / nvidia-smi", vram.available, vram.format_short())

    # 2. Ollama / LLM reachability
    image_provider = create_image_provider(config)
    mesh_provider = create_mesh_provider(config)
    agent = TechnicalDirectorAgent(
        config=config,
        image_provider=image_provider,
        mesh_provider=mesh_provider,
    )
    llm_ok, llm_detail = agent.health_check()
    _record("LLM Endpoint", llm_ok, llm_detail)

    # 3. Active Image Model Profile files check
    active_profile = agent.get_active_profile()
    if active_profile is not None:
        missing: list[str] = []
        if active_profile.system_prompt_file and not active_profile.system_prompt_file.exists():
            missing.append(str(active_profile.system_prompt_file))
        for mode, wf_path in active_profile.workflows.items():
            if not wf_path.exists():
                missing.append(f"{mode}:{wf_path}")
        if missing:
            _record("Image Profile Files", False, f"Missing: {', '.join(missing)}")
        else:
            _record(
                "Image Profile Files",
                True,
                f"Profile '{active_profile.name}' ({', '.join(active_profile.workflows.keys())})",
            )

    # 4. ComfyUI reachability
    img_ok, img_detail = image_provider.health_check()
    _record("ComfyUI Endpoint", img_ok, img_detail)

    # 5. Isolated 3D venv Python binary + worker script
    mesh_ok, mesh_detail = mesh_provider.health_check()
    _record("3D Venv & Worker", mesh_ok, mesh_detail)

    # 6. Output directories
    img_dir = resolve_project_path(config.get("image", {}).get("output_dir", "outputs/images"))
    mesh_dir = resolve_project_path(config.get("mesh3d", {}).get("output_dir", "outputs/meshes"))
    try:
        img_dir.mkdir(parents=True, exist_ok=True)
        mesh_dir.mkdir(parents=True, exist_ok=True)
        _record("Output Directories", True, f"{img_dir} & {mesh_dir}")
    except Exception as exc:
        _record("Output Directories", False, str(exc))

    print("======================================")
    if all_ok:
        print("All preflight checks passed.")
        return 0
    print("One or more preflight checks failed. See setup/SETUP.md for setup steps.")
    return 1


def run_cli_pipeline(
    prompt: str,
    config_path: str | None = None,
    backend: str | None = None,
    seed: int | None = None,
    profile_name: str | None = None,
    input_images: list[str] | None = None,
) -> int:
    """Execute the full Text -> 2D -> 3D pipeline from the command line."""
    config = load_config(config_path)
    agent = TechnicalDirectorAgent(config=config)
    result = agent.run(
        user_prompt=prompt,
        backend=backend,
        seed=seed,
        profile_name=profile_name,
        input_images=[Path(p) for p in (input_images or [])],
        on_log=print,
    )

    print("\n=== Pipeline Summary ===")
    if result.image_path:
        print(f"2D Image: {result.image_path}")
    if result.mesh_path:
        print(f"3D Mesh:  {result.mesh_path}")
    if result.final_response:
        print(f"Agent:    {result.final_response}")
    if result.error:
        print(f"Error:    {result.error}", file=sys.stderr)
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Sequential Multi-Modal AI Pipeline (Text -> 2D -> 3D)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run preflight health checks (Ollama, ComfyUI, 3d-venv, nvidia-smi).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run the sequential Text -> 2D -> 3D pipeline for the given prompt.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Image model profile name from config.yaml (e.g. flux3_klein, animagine_xl).",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Optional reference image path (repeatable: 1 -> i2i, 2+ -> mi2i).",
    )
    parser.add_argument(
        "--backend",
        choices=["trellis", "hunyuan3d"],
        default=None,
        help="Override configured 3D backend.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic integer seed for ComfyUI.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the standalone 4-tab Gradio browser UI.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (defaults to config.yaml).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check:
        return run_preflight_checks(config_path=args.config)
    if args.prompt:
        return run_cli_pipeline(
            prompt=args.prompt,
            config_path=args.config,
            backend=args.backend,
            seed=args.seed,
            profile_name=args.profile,
            input_images=args.image,
        )
    if args.ui:
        from app import launch_ui

        launch_ui(config_path=args.config)
        return 0

    print("No action specified. Use --check, --prompt \"...\", or --ui (or run app.py).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
