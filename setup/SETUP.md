# Fresh Installation Guide (`D:\LocalAI\`)

This guide configures a clean, local-first **Text -> 2D -> 3D** pipeline on a single Windows PC (**8GB VRAM / 32GB System RAM**), keeping all model caches and runtimes on `D:\LocalAI\` so `C:\` remains clean.

---

## Directory Layout

```text
D:\LocalAI\
├── models\
│   ├── ollama\          # OLLAMA_MODELS (qwen2.5:7b)
│   └── huggingface\     # HF_HOME (TRELLIS / Hunyuan3D weights)
├── runtimes\
│   ├── ComfyUI\         # Fresh ComfyUI installation
│   └── 3d-venv\         # Isolated Python 3.10/3.11 venv for 3D generation
└── local-3d-agent\      # This Git workspace
```

---

## Step 1: Configure `D:\LocalAI\` Environment Variables

Run the environment setup script in PowerShell:

```powershell
cd D:\LocalAI\local-3d-agent
.\setup\setup_env.ps1
```

This sets persistent Windows User environment variables:
- `OLLAMA_MODELS=D:\LocalAI\models\ollama`
- `HF_HOME=D:\LocalAI\models\huggingface`
- `HUGGINGFACE_HUB_CACHE=D:\LocalAI\models\huggingface\hub`
- `TORCH_HOME=D:\LocalAI\models\torch`
- `PIP_CACHE_DIR=D:\LocalAI\cache\pip`
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

> **Important:** Open a **new** PowerShell window (and quit/relaunch the Ollama system tray app if already running) so all processes inherit the new variables.

---

## Step 2: Install Ollama & Pull `qwen2.5:7b`

1. Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).
2. Confirm Ollama sees the `D:\LocalAI\models\ollama` directory (restart Ollama tray icon after running `setup_env.ps1`).
3. Pull the tool-calling LLM:

```powershell
ollama pull qwen2.5:7b
```

4. Verify Ollama API is reachable:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

> **VRAM Rule:** The orchestrator sends `extra_body={"keep_alive": 0}` on every request so Ollama immediately unloads `qwen2.5:7b` from your 8GB VRAM before ComfyUI starts.

---

## Step 3: Install ComfyUI (`D:\LocalAI\runtimes\ComfyUI`)

1. Clone ComfyUI onto `D:\LocalAI\runtimes\ComfyUI`:

```powershell
cd D:\LocalAI\runtimes
git clone https://github.com/comfyanonymous/ComfyUI.git ComfyUI
cd ComfyUI
```

2. Create a dedicated Python 3.10 or 3.11 virtual environment inside ComfyUI and install PyTorch (CUDA 12.1/12.4) + requirements:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

3. Place an 8GB-friendly checkpoint (e.g., an FP8/GGUF Flux or SDXL checkpoint) inside `D:\LocalAI\runtimes\ComfyUI\models\checkpoints\`.
4. Launch ComfyUI with low-VRAM offloading so it fits comfortably inside 8GB VRAM + 32GB RAM:

```powershell
.\venv\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 --lowvram
```

5. Update `workflows\comfy_flux_api.json` with your exact checkpoint filename (and, if you export a custom workflow from ComfyUI with **Dev Mode -> Save (API Format)**, update `prompt_node_id`, `seed_node_id`, and `save_node_id` in `config.yaml`).

> **VRAM Rule:** Immediately after downloading the generated PNG, `providers/image_comfyui.py` calls `POST http://127.0.0.1:8188/free` with `{"unload_models": true, "free_memory": true}` so ComfyUI releases all VRAM before 3D generation begins.

---

## Step 4: Create the Isolated 3D Environment (`D:\LocalAI\runtimes\3d-venv`)

Running TRELLIS or Hunyuan3D in an isolated subprocess ensures the OS reclaims **100% of VRAM** as soon as the worker exits.

1. Create a Python 3.10 or 3.11 venv (recommended: Python 3.10/3.11 for broad CUDA wheel support):

```powershell
py -3.11 -m venv D:\LocalAI\runtimes\3d-venv
D:\LocalAI\runtimes\3d-venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

2. Install **one** (or both) of the 3D backends inside `D:\LocalAI\runtimes\3d-venv`:

### Option A: TRELLIS
Follow the official Microsoft TRELLIS Windows/CUDA installation instructions into `D:\LocalAI\runtimes\3d-venv`, or clone TRELLIS to `D:\LocalAI\runtimes\TRELLIS` and set:
```powershell
[System.Environment]::SetEnvironmentVariable("TRELLIS_DIR", "D:\LocalAI\runtimes\TRELLIS", "User")
```
Recommended 8GB VRAM settings (configured automatically by `scripts/run_3d_worker.py` when `--low-vram` is enabled):
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- `HF_HOME=D:\LocalAI\models\huggingface`
- CPU offloading into the 32GB system RAM pool where supported by the pipeline.

### Option B: Hunyuan3D-2
Clone Hunyuan3D-2 to `D:\LocalAI\runtimes\Hunyuan3D-2`, install its requirements into `D:\LocalAI\runtimes\3d-venv`, and optionally set:
```powershell
[System.Environment]::SetEnvironmentVariable("HUNYUAN3D_DIR", "D:\LocalAI\runtimes\Hunyuan3D-2", "User")
```
Set `mesh3d.backend: "hunyuan3d"` in `config.yaml` (or choose it in the browser UI).

---

## Step 5: Install Orchestrator & Browser UI Dependencies

Create a lightweight virtual environment inside the project workspace:

```powershell
cd D:\LocalAI\local-3d-agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Verify `config.yaml` exists (pre-populated from `config.example.yaml`). If you plan to use a remote OpenAI-compatible API later, copy `.env.example` to `.env` and populate `LLM_API_KEY`.

---

## Step 6: Verify & Launch

Run the preflight check:

```powershell
python main.py --check
```

Then start the full local stack and browser UI (`http://127.0.0.1:7860`):

```powershell
.\start.ps1
```
