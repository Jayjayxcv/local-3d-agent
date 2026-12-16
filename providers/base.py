"""Abstract provider interfaces, image model profiles, result models, and config loading."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the workspace root if it is not absolute."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load `.env` and YAML configuration (`config.yaml` by default)."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    if config_path is None:
        candidate = PROJECT_ROOT / "config.yaml"
        if not candidate.exists():
            candidate = PROJECT_ROOT / "config.example.yaml"
    else:
        candidate = resolve_project_path(config_path)

    if not candidate.exists():
        raise FileNotFoundError(f"Configuration file not found: {candidate}")

    with candidate.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config structure in {candidate}")

    return data


def resolve_llm_api_key(llm_cfg: dict[str, Any]) -> str:
    """Resolve the LLM API key from environment variables or fallback default."""
    env_name = str(llm_cfg.get("api_key_env") or "LLM_API_KEY")
    env_value = os.environ.get(env_name, "").strip()
    if env_value:
        return env_value
    return str(llm_cfg.get("default_api_key") or "ollama")


@dataclass
class ImageModelProfile:
    """Configuration for a swappable 2D image model profile."""

    name: str
    system_prompt_file: Path | None
    workflows: dict[str, Path]
    prompt_id: str = "6"
    sampler_id: str = "3"
    upsampler_toggle_id: str | None = None
    save_id: str = "9"
    image_input_ids: list[str] = field(default_factory=list)
    enable_upsampler: bool = False

    def load_system_prompt(self) -> str:
        """Read the profile's system prompt text from disk (empty string if unset)."""
        if self.system_prompt_file is None:
            return ""
        if not self.system_prompt_file.exists():
            raise FileNotFoundError(
                f"System prompt file for profile '{self.name}' not found: {self.system_prompt_file}"
            )
        return self.system_prompt_file.read_text(encoding="utf-8").strip()

    @staticmethod
    def select_workflow_mode(num_images: int) -> str:
        """Select workflow mode based on the number of reference images supplied."""
        if num_images <= 0:
            return "t2i"
        if num_images == 1:
            return "i2i"
        return "mi2i"

    def get_workflow_path(self, mode: str) -> Path:
        """Return the workflow JSON path for the requested mode or raise a clear error."""
        if mode not in self.workflows:
            available = ", ".join(sorted(self.workflows.keys())) or "none"
            raise ValueError(
                f"Image profile '{self.name}' does not support '{mode}' "
                f"(configured workflows: {available})."
            )
        return self.workflows[mode]


def parse_image_profiles(
    image_cfg: dict[str, Any],
) -> tuple[str, dict[str, ImageModelProfile]]:
    """Parse `image.profiles` and `image.active_profile` from config.yaml."""
    raw_profiles = image_cfg.get("profiles")
    profiles: dict[str, ImageModelProfile] = {}

    if isinstance(raw_profiles, dict) and raw_profiles:
        for name, raw in raw_profiles.items():
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid image profile entry for '{name}'.")

            raw_sys_prompt = raw.get("system_prompt_file")
            sys_prompt_path = (
                resolve_project_path(raw_sys_prompt) if raw_sys_prompt else None
            )

            raw_workflows = raw.get("workflows") or {}
            if not isinstance(raw_workflows, dict) or not raw_workflows:
                raise ValueError(f"Image profile '{name}' must define at least one workflow.")
            workflows = {
                str(mode).strip().lower(): resolve_project_path(path_val)
                for mode, path_val in raw_workflows.items()
                if path_val
            }

            nodes = raw.get("nodes") or {}
            upsampler_toggle = nodes.get("upsampler_toggle_id")
            raw_img_ids = nodes.get("image_input_ids") or []

            profiles[str(name)] = ImageModelProfile(
                name=str(name),
                system_prompt_file=sys_prompt_path,
                workflows=workflows,
                prompt_id=str(nodes.get("prompt_id", "6")),
                sampler_id=str(nodes.get("sampler_id", "3")),
                upsampler_toggle_id=(
                    str(upsampler_toggle) if upsampler_toggle is not None else None
                ),
                save_id=str(nodes.get("save_id", "9")),
                image_input_ids=[str(nid) for nid in raw_img_ids],
                enable_upsampler=bool(raw.get("enable_upsampler", False)),
            )

        active = str(image_cfg.get("active_profile") or next(iter(profiles)))
        if active not in profiles:
            raise ValueError(
                f"Configured active_profile '{active}' not found in image.profiles "
                f"({', '.join(profiles.keys())})."
            )
        return active, profiles

    # Legacy single-workflow fallback
    legacy_workflow = resolve_project_path(
        image_cfg.get("workflow_path", "workflows/comfy_flux_api.json")
    )
    fallback_profile = ImageModelProfile(
        name="default",
        system_prompt_file=None,
        workflows={"t2i": legacy_workflow},
        prompt_id=str(image_cfg.get("prompt_node_id", "6")),
        sampler_id=str(image_cfg.get("seed_node_id", "3")),
        upsampler_toggle_id=None,
        save_id=str(image_cfg.get("save_node_id", "9")),
        image_input_ids=[],
        enable_upsampler=False,
    )
    return "default", {"default": fallback_profile}


@dataclass
class ImageGenerationResult:
    """Output metadata from a 2D image generation provider."""

    image_path: Path
    prompt: str
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Mesh3DResult:
    """Output metadata from a 3D mesh generation provider."""

    mesh_path: Path
    source_image: Path
    backend: str
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ImageProvider(ABC):
    """Abstract base class for swappable 2D image generation providers."""

    @abstractmethod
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
        """Generate a 2D image and explicitly free VRAM before returning."""

    @abstractmethod
    def unload(self) -> None:
        """Explicitly evict models and free GPU VRAM."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Return (is_healthy, detail_message) for preflight checks."""


class Mesh3DProvider(ABC):
    """Abstract base class for swappable 3D mesh generation providers."""

    @abstractmethod
    def generate(
        self,
        image_path: Path,
        output_dir: Path | None = None,
        backend: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> Mesh3DResult:
        """Generate a 3D `.glb` mesh from an input PNG image."""

    @abstractmethod
    def health_check(self) -> tuple[bool, str]:
        """Return (is_healthy, detail_message) for preflight checks."""
