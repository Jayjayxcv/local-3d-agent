# Local 3D Agent — End-to-End Local Text-to-3D AI Pipeline
<img width="2812" height="1954" alt="image" src="https://github.com/user-attachments/assets/4c26a790-95d6-4ba4-aaa9-144e656c6f35" />


![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![CUDA 12.4 / 13.0](https://img.shields.io/badge/CUDA-Enabled-76B900?logo=nvidia&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![ComfyUI](https://img.shields.io/badge/2D-ComfyUI-blueviolet)

A standalone, privacy-first multi-modal AI pipeline that transforms plain-text ideas into 2D concept art and exportable 3D meshes—running **100% locally on a single 8GB VRAM consumer GPU** with zero cloud API costs and no external 3D engine dependencies (no Blender, Unity, or Godot required).

---

## 🎯 Why This Project Exists

Running an LLM, a modern diffusion model, and an image-to-3D reconstruction model on an **8GB VRAM** graphics card typically results in immediate Out-Of-Memory (OOM) crashes.

**Local 3D Agent** solves this through a **strict sequential orchestration architecture** with explicit VRAM eviction between every stage, paired with a clean 4-tab browser UI and modular configuration so models and runtimes can be swapped without duplicating multi-gigabyte weights.

---

## ✨ Key Features

- **End-to-End Local Pipeline (`Text → 2D → 3D`):** Describe an object in plain English; the local LLM expands it into a 3D-friendly concept art prompt, ComfyUI renders an isolated studio-lit image, and an isolated 3D backend reconstructs a downloadable `.glb` mesh.
- **8GB VRAM Memory Orchestration:** Automatically evicts each model from GPU memory before loading the next:
  - **Ollama LLM:** Unloaded immediately via `keep_alive: 0`.
  - **ComfyUI (2D):** Cleared via `POST /free` (`unload_models` + `free_memory`).
  - **3D Generator:** Runs in an isolated subprocess that releases 100% of VRAM upon exit.
- **Standalone 4-Tab Browser UI (Gradio):**
  1. **Full Pipeline (`Text -> 2D -> 3D`):** One-click Text (with optional reference images) $\rightarrow$ 2D Image $\rightarrow$ Interactive 3D Viewer.
  2. **LLM Chat Only:** Direct chat with your configured OpenAI-compatible/Ollama LLM (`keep_alive: 0` VRAM eviction).
  3. **2D Image Only:** Direct prompt-to-ComfyUI generation without loading the LLM.
  4. **3D Mesh Only:** Upload any local PNG to generate a `.glb` mesh via the isolated 3D worker.
- **Dynamic Image Model Profiles:** Switch profiles (`flux3_klein`, `animagine_xl`, etc.) on the fly from the UI dropdown—automatically loading the profile's system prompt file, selecting `t2i` / `i2i` / `mi2i` workflows from reference image count, and injecting `enable_upsampler`.
- **Modular & Swappable Stack:** Model weights, runtimes, and Hugging Face/Ollama caches are decoupled from the codebase and managed via `config.yaml` and `.env`.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[User Text Prompt] --> B[Orchestrator / Gradio UI]
    B --> C[Ollama: qwen2.5:7b<br/>Prompt Expansion]
    C -- "Evict VRAM (keep_alive: 0)" --> D[ComfyUI: FLUX 3 Image Klein INT8<br/>Isolated 2D Concept Art]
    D -- "Evict VRAM (POST /free)" --> E[3D Subprocess: TRELLIS / Hunyuan3D<br/>Image-to-3D Mesh]
    E -- "Process Exit (VRAM Freed)" --> F[Interactive 3D Viewer & .glb Export]
```

### Current Local Stack
| Stage | Runtime | Default Model | Notes |
| :--- | :--- | :--- | :--- |
| **LLM / Prompting** | Ollama (OpenAI-compatible API) | `qwen2.5:7b` | Expands short user requests into detailed, 3D-ready captions. |
| **2D Concept Art** | ComfyUI (API Workflow) | **FLUX 3 Image Klein (INT8)** | Uses split `diffusion_models`, `text_encoders` (`Qwen3-VL-4B`), and `vae` (`FLUX.2 VAE`) with DynamicVRAM. |
| **3D Reconstruction** | Isolated Python 3.11 (`3d-venv`) | TRELLIS / Hunyuan3D | Decoupled dependencies to prevent PyTorch/CUDA conflicts with ComfyUI. |
| **Frontend & Orchestration** | Python 3.11 (`.venv`) | Gradio | Lightweight local web server (`http://127.0.0.1:7860`). |

---

## 📁 Project Structure

All heavy model weights, caches, and third-party runtimes live outside the Git repository to keep version control lightweight and privacy-safe.

```text
local-3d-agent/
├── app.py                              # 4-tab Gradio web interface (http://127.0.0.1:7860)
├── main.py                             # CLI entry point & `main.py --check` preflight checks
├── start.ps1                           # One-click launcher (Ollama, ComfyUI --lowvram, checks, UI)
├── config.example.yaml                 # Sanitized template (copy to gitignored config.yaml)
├── .env.example                        # Optional LLM_API_KEY & second-drive env overrides
├── requirements.txt                    # Lightweight orchestrator & UI dependencies
├── orchestrator/
│   ├── __init__.py
│   ├── agent.py                        # Sequential OpenAI-SDK tool loop & profile prompt loader
│   ├── tools.py                        # Tool schemas & sequential VRAM-logged dispatcher
│   └── vram.py                         # `nvidia-smi` VRAM snapshot helper
├── providers/
│   ├── __init__.py                     # Config-driven provider factories
│   ├── base.py                         # Abstract ImageProvider / Mesh3DProvider & profile loader
│   ├── image_comfyui.py                # ComfyUI WebSocket/REST client + mandatory POST /free
│   └── mesh_subprocess.py              # Isolated 3D subprocess runner with timeout & cleanup
├── prompts/
│   ├── flux3_klein.txt                 # FLUX.3 Klein caption/edit system prompt
│   └── animagine_xl_tags.txt           # Animagine XL Danbooru tag system prompt
├── scripts/
│   └── run_3d_worker.py                # Isolated worker inside `3d-venv` (Hunyuan3D-2 / TRELLIS)
├── workflows/
│   ├── flux3_klein_t2i_api.json        # FLUX.3 Klein INT8 Text-to-Image API workflow
│   ├── flux3_klein_i2i_api.json        # FLUX.3 Klein INT8 Image-to-Image API workflow
│   ├── flux3_klein_mi2i_api.json       # FLUX.3 Klein INT8 Multi-Image API workflow
│   ├── animagine_t2i_api.json          # Animagine XL Text-to-Image API workflow
│   └── comfy_flux_api.json             # Generic SDXL/Flux API workflow template
└── setup/
    ├── setup_env.ps1                   # Redirects OLLAMA_MODELS & HF_HOME off C:\
    └── SETUP.md                        # Step-by-step runtime installation guide
```

---

## 🚀 Quick Start

### Prerequisites
- **Hardware:** NVIDIA GPU with $\ge$ 8GB VRAM (tested on RTX 2080) & 32GB System RAM.
- **Software:** Windows 10/11, Python 3.11, Git, and CUDA 12.4+. *(MSVC v143 C++ Build Tools + CUDA Toolkit are only required if compiling optional texture-painting extensions; shape-only Hunyuan3D-2 runs without them.)*

### 1. Clone & Configure Environment
```powershell
git clone https://github.com/Jayjayxcv/local-3d-agent.git
cd local-3d-agent

# Create and activate the orchestrator virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Create your local config from the template
Copy-Item config.example.yaml config.yaml
```

Update paths in `config.yaml` (if not using the default `D:\LocalAI\` layout), optionally copy `.env.example` to `.env` if using a remote OpenAI-compatible API, and follow [setup/SETUP.md](setup/SETUP.md) to set up Ollama, ComfyUI, and `D:\LocalAI\runtimes\3d-venv`.

### 2. Pull the Default LLM
```powershell
ollama pull qwen2.5:7b
```

### 3. Launch the Stack
Run the one-click launcher (verifies Ollama, starts ComfyUI with `--lowvram` if not already running, runs `python main.py --check`, and launches the UI):
```powershell
.\start.ps1
```
Or start services manually and run:
```powershell
python main.py --check
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.

---

## 🗺️ Roadmap

- [x] Isolated multi-environment architecture (`local-3d-agent`, `ComfyUI`, `3d-venv`)
- [x] Sequential VRAM eviction across Ollama, ComfyUI, and 3D subprocesses
- [x] FLUX 3 Image Klein INT8 integration with ComfyUI API (`t2i`, `i2i`, `mi2i`)
- [x] Dynamic **Model Profiles** in `config.yaml` & Gradio UI (auto-switching system prompts, `t2i`/`i2i`/`mi2i` workflows, and `enable_upsampler` toggle)
- [ ] Batch generation and automated mesh post-processing / decimation
