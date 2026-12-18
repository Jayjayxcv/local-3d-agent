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
  1. **Full Pipeline:** One-click Text $\rightarrow$ 2D Image $\rightarrow$ Interactive 3D Viewer.
  2. **LLM Chat:** Direct prompt brainstorming and refinement with your local LLM.
  3. **2D Image Generation:** Standalone concept art generation via ComfyUI API.
  4. **Image-to-3D:** Upload any existing 2D image to generate a 3D mesh.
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
├── app.py                     # 4-tab Gradio web interface
├── main.py                    # CLI entry point & preflight environment checks
├── config.yaml                # Model endpoints, workflow paths, and node mappings
├── .env.example               # Template for local paths and environment overrides
├── requirements.txt           # Lightweight orchestrator & UI dependencies
├── orchestrator/
│   └── agent.py               # Sequential pipeline logic & VRAM eviction hooks
├── providers/
│   ├── llm_ollama.py          # Local OpenAI-compatible Ollama client
│   ├── image_comfyui.py       # ComfyUI WebSocket/REST API client
│   └── mesh_3d.py             # Subprocess runner for isolated 3D generation
├── workflows/
│   └── comfy_flux_api.json    # Exported ComfyUI API workflow template
└── setup/
    ├── setup_env.ps1          # Redirects OLLAMA_MODELS & HF_HOME off C:\
    └── SETUP.md               # Step-by-step runtime installation guide
```

---

## 🚀 Quick Start

### Prerequisites
- **Hardware:** NVIDIA GPU with $\ge$ 8GB VRAM (tested on RTX 2080) & 32GB System RAM.
- **Software:** Windows 10/11, Python 3.11, Git, CUDA Toolkit 12.4+, and MSVC v143 C++ Build Tools (for 3D extensions).

### 1. Clone & Configure Environment
```powershell
git clone https://github.com/<your-username>/local-3d-agent.git
cd local-3d-agent

# Create and activate the orchestrator virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and update paths in `config.yaml` to match your local Ollama, ComfyUI, and `3d-venv` installations.

### 2. Start Local Services
1. Start **Ollama** and pull the default LLM:
   ```powershell
   ollama pull qwen2.5:7b
   ```
2. Start **ComfyUI** (with your exported API workflow in `workflows/`):
   ```powershell
   python main.py
   ```

### 3. Run Preflight Checks & Launch UI
```powershell
python main.py --check
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.

---

## 🗺️ Roadmap

- [x] Isolated multi-environment architecture (`local-3d-agent`, `ComfyUI`, `3d-venv`)
- [x] Sequential VRAM eviction across Ollama, ComfyUI, and 3D subprocesses
- [x] FLUX 3 Image Klein INT8 integration with CUDA-accelerated ComfyUI backend
- [ ] Dynamic **Model Profiles** in `config.yaml` & Gradio UI (auto-switching system prompts and `t2i`/`i2i`/`mi2i` workflows)
- [ ] Batch generation and automated mesh post-processing / decimation
