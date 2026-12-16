"""Provider package exports and configuration-driven factories."""

from __future__ import annotations

from typing import Any

from providers.base import (
    ImageGenerationResult,
    ImageModelProfile,
    ImageProvider,
    Mesh3DProvider,
    Mesh3DResult,
    load_config,
    parse_image_profiles,
    resolve_llm_api_key,
    resolve_project_path,
)
from providers.image_comfyui import ComfyUIImageProvider
from providers.mesh_subprocess import SubprocessMesh3DProvider


def create_image_provider(config: dict[str, Any]) -> ImageProvider:
    """Instantiate the configured ImageProvider from config.yaml."""
    image_cfg = config.get("image", {})
    provider_name = str(image_cfg.get("provider", "comfyui")).strip().lower()
    if provider_name == "comfyui":
        return ComfyUIImageProvider(image_cfg)
    raise ValueError(f"Unsupported image provider in config: {provider_name!r}")


def create_mesh_provider(config: dict[str, Any]) -> Mesh3DProvider:
    """Instantiate the configured Mesh3DProvider from config.yaml."""
    mesh_cfg = config.get("mesh3d", {})
    provider_name = str(mesh_cfg.get("provider", "subprocess")).strip().lower()
    if provider_name == "subprocess":
        return SubprocessMesh3DProvider(mesh_cfg)
    raise ValueError(f"Unsupported 3D mesh provider in config: {provider_name!r}")


__all__ = [
    "ComfyUIImageProvider",
    "ImageGenerationResult",
    "ImageModelProfile",
    "ImageProvider",
    "Mesh3DProvider",
    "Mesh3DResult",
    "SubprocessMesh3DProvider",
    "create_image_provider",
    "create_mesh_provider",
    "load_config",
    "parse_image_profiles",
    "resolve_llm_api_key",
    "resolve_project_path",
]
