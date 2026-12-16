"""Standalone 3D inference worker executed inside D:\\LocalAI\\runtimes\\3d-venv.

This script intentionally has zero imports from the parent orchestrator so it runs
cleanly inside the isolated 3D virtual environment. On process exit, Windows/CUDA
reclaims 100% of VRAM automatically.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path


def _configure_memory_env(low_vram: bool) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if low_vram:
        # Helps TRELLIS / spconv run stably under 8GB VRAM constraints
        os.environ.setdefault("SPCONV_ALGO", "native")


def _attach_optional_repo_path(env_var: str) -> None:
    repo_dir = os.environ.get(env_var, "").strip()
    if repo_dir and Path(repo_dir).exists() and repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def _cleanup_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_trellis(input_path: Path, output_path: Path, low_vram: bool, seed: int) -> None:
    """Adapter for Microsoft TRELLIS image-to-3D `.glb` generation."""
    _attach_optional_repo_path("TRELLIS_DIR")

    try:
        from PIL import Image
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils
    except ImportError as exc:
        raise ImportError(
            "TRELLIS is not installed in D:\\LocalAI\\runtimes\\3d-venv. "
            "Install TRELLIS dependencies into 3d-venv or set TRELLIS_DIR to your clone. "
            f"(Original import error: {exc})"
        ) from exc

    model_id = os.environ.get("TRELLIS_MODEL_ID", "microsoft/TRELLIS-image-large")
    print(f"Loading TRELLIS pipeline ({model_id}, low_vram={low_vram})...", flush=True)
    pipeline = TrellisImageTo3DPipeline.from_pretrained(model_id)

    if low_vram and hasattr(pipeline, "enable_model_cpu_offload"):
        pipeline.enable_model_cpu_offload()
    elif hasattr(pipeline, "cuda"):
        pipeline.cuda()

    image = Image.open(input_path).convert("RGBA")
    print(f"Running TRELLIS inference on {input_path.name} (seed={seed})...", flush=True)
    outputs = pipeline.run(image, seed=seed)

    gaussian = outputs["gaussian"][0]
    mesh = outputs["mesh"][0]
    glb = postprocessing_utils.to_glb(
        gaussian,
        mesh,
        simplify=0.95,
        texture_size=1024,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output_path))
    print(f"Exported TRELLIS GLB to {output_path}", flush=True)


def _install_hunyuan_transformers5_compat() -> None:
    """Remap legacy transformers<5 DINOv2 conditioner keys for transformers>=5."""
    try:
        import torch
        from hy3dgen.shapegen.models.conditioner import DualImageEncoder, SingleImageEncoder
    except Exception:
        return

    def _remap_dinov2_state_dict(
        module: object,
        state_dict: dict[str, "torch.Tensor"],
    ) -> dict[str, "torch.Tensor"]:
        target_keys = module.state_dict().keys()
        expects_v5 = any(".attention.q_proj." in k for k in target_keys)
        has_v4 = any(".attention.attention.query." in k for k in state_dict)
        if not (expects_v5 and has_v4):
            return state_dict

        remapped: dict[str, "torch.Tensor"] = {}
        for key, value in state_dict.items():
            if ".mlp.weights_in.weight" in key:
                gate, up = torch.chunk(value, 2, dim=0)
                remapped[key.replace(".mlp.weights_in.weight", ".mlp.gate_proj.weight")] = gate
                remapped[key.replace(".mlp.weights_in.weight", ".mlp.up_proj.weight")] = up
            elif ".mlp.weights_in.bias" in key:
                gate, up = torch.chunk(value, 2, dim=0)
                remapped[key.replace(".mlp.weights_in.bias", ".mlp.gate_proj.bias")] = gate
                remapped[key.replace(".mlp.weights_in.bias", ".mlp.up_proj.bias")] = up
            else:
                new_key = (
                    key.replace(".attention.attention.query.", ".attention.q_proj.")
                    .replace(".attention.attention.key.", ".attention.k_proj.")
                    .replace(".attention.attention.value.", ".attention.v_proj.")
                    .replace(".attention.output.dense.", ".attention.o_proj.")
                    .replace(".mlp.weights_out.", ".mlp.down_proj.")
                )
                remapped[new_key] = value
        return remapped

    for cls in (SingleImageEncoder, DualImageEncoder):
        if getattr(cls, "_v5_compat_patched", False):
            continue
        orig_load = cls.load_state_dict

        def _patched_load(self, state_dict, strict: bool = True, assign: bool = False, _orig=orig_load):
            mapped = _remap_dinov2_state_dict(self, state_dict)
            return _orig(self, mapped, strict=strict, assign=assign)

        cls.load_state_dict = _patched_load
        cls._v5_compat_patched = True


def _enable_hunyuan_stage_offload(pipeline: object) -> None:
    """Offload Hunyuan3D-2 conditioner, DiT model, and VAE across 32GB RAM sequentially.

    Upstream `Hunyuan3DDiTFlowMatchingPipeline` inherits `enable_model_cpu_offload()`
    from diffusers without registering `self.components` or preserving `self.device`,
    so we explicitly stage `conditioner -> model -> vae` one module at a time on CUDA.
    """
    import torch

    if not torch.cuda.is_available():
        return

    cuda_dev = torch.device("cuda")
    pipeline.device = cuda_dev

    orig_encode_cond = pipeline.encode_cond

    def _staged_encode_cond(*args, **kwargs):
        pipeline.conditioner.to(cuda_dev)
        try:
            return orig_encode_cond(*args, **kwargs)
        finally:
            pipeline.conditioner.to("cpu")
            torch.cuda.empty_cache()

    pipeline.encode_cond = _staged_encode_cond

    orig_model_forward = pipeline.model.forward

    def _staged_model_forward(*args, **kwargs):
        first_param = next(pipeline.model.parameters(), None)
        if first_param is not None and first_param.device.type != "cuda":
            pipeline.model.to(cuda_dev)
        return orig_model_forward(*args, **kwargs)

    pipeline.model.forward = _staged_model_forward

    orig_export = pipeline._export

    def _staged_export(*args, **kwargs):
        pipeline.model.to("cpu")
        torch.cuda.empty_cache()
        pipeline.vae.to(cuda_dev)
        try:
            return orig_export(*args, **kwargs)
        finally:
            pipeline.vae.to("cpu")
            torch.cuda.empty_cache()

    pipeline._export = _staged_export


def run_hunyuan3d(input_path: Path, output_path: Path, low_vram: bool, seed: int) -> None:
    """Adapter for Tencent Hunyuan3D-2 image-to-3D `.glb` generation."""
    _attach_optional_repo_path("HUNYUAN3D_DIR")

    try:
        import torch
        from PIL import Image
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    except ImportError as exc:
        raise ImportError(
            "Hunyuan3D-2 (`hy3dgen`) is not installed in D:\\LocalAI\\runtimes\\3d-venv. "
            "Install Hunyuan3D-2 into 3d-venv or set HUNYUAN3D_DIR to your clone. "
            f"(Original import error: {exc})"
        ) from exc

    _install_hunyuan_transformers5_compat()

    model_id = os.environ.get("HUNYUAN3D_MODEL_ID", "tencent/Hunyuan3D-2")
    subfolder = os.environ.get("HUNYUAN3D_SUBFOLDER", "hunyuan3d-dit-v2-0")
    print(f"Loading Hunyuan3D pipeline ({model_id}/{subfolder}, low_vram={low_vram})...", flush=True)

    load_device = "cpu" if low_vram else ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_id,
        subfolder=subfolder,
        device=load_device,
    )
    if low_vram:
        _enable_hunyuan_stage_offload(pipeline)

    image = Image.open(input_path).convert("RGBA")
    print(f"Running Hunyuan3D shape inference on {input_path.name} (seed={seed})...", flush=True)
    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
    mesh = pipeline(image=image, generator=generator)[0]

    # Optional texture painting if installed and enabled
    if os.environ.get("HUNYUAN3D_ENABLE_TEXTURE", "0") == "1":
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(model_id)
            if low_vram and hasattr(paint_pipe, "enable_model_cpu_offload"):
                paint_pipe.enable_model_cpu_offload()
            mesh = paint_pipe(mesh, image=image)
        except Exception as tex_exc:
            print(f"Texture stage skipped ({tex_exc}); exporting untextured mesh.", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path))
    print(f"Exported Hunyuan3D GLB to {output_path}", flush=True)


BACKENDS = {
    "trellis": run_trellis,
    "hunyuan3d": run_hunyuan3d,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated 3D mesh worker (outputs a .glb file from an input PNG)."
    )
    parser.add_argument("--input", required=True, help="Path to input 2D PNG image.")
    parser.add_argument("--output", required=True, help="Path to output 3D .glb file.")
    parser.add_argument(
        "--backend",
        default="trellis",
        choices=sorted(BACKENDS.keys()),
        help="3D generator backend adapter to invoke.",
    )
    parser.add_argument(
        "--low-vram",
        action="store_true",
        help="Enable 8GB VRAM / 32GB RAM CPU-offloading safeguards.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic generation seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _configure_memory_env(args.low_vram)

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        print(f"Error: Input image does not exist: {input_path}", file=sys.stderr, flush=True)
        return 2

    runner = BACKENDS[args.backend]
    try:
        runner(input_path, output_path, args.low_vram, args.seed)
    except Exception as exc:
        print(f"3D worker error ({args.backend}): {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        _cleanup_cuda()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
