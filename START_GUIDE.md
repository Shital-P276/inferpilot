# InferPilot — Start Guide

This guide gets InferPilot running on **Windows 10/11**. It assumes you have never used this project before.

## 1. What is InferPilot?

InferPilot is an adaptive inference system for camera-trap animal photos (iWildCam, 182 classes).

Instead of always using the biggest model, it has three models:

- **Fast** — small MobileNetV3, cheapest
- **Balanced** — ResNet18, middle
- **Heavy** — ConvNeXt-Base, most accurate but most expensive

A **gateway** looks at each image and sends it to the cheapest tier that is likely to be correct. The main strategy is the **correctness gate (V2b)**. Prometheus and Grafana show live latency and routing metrics, and a small browser demo shows the routing decision for each image.

## 2. What to install first

| Tool | Version | Why |
|---|---|---|
| Git for Windows | latest 2.x | clone the repo |
| Docker Desktop | latest 4.x, WSL 2 backend, Compose v2 | runs the services, Prometheus, Grafana |
| NVIDIA GPU driver | current driver with CUDA 12.4 support | the default stack uses an NVIDIA GPU |
| Python | 3.11.x | only for the demo GUI (standard library only) |
| k6 | optional, latest | load tests |

- Install Docker Desktop and open it once. Wait until it says **Engine running**.
- If you do not have an NVIDIA GPU, the default `docker-compose.yml` will not start because it reserves an NVIDIA GPU. See Troubleshooting.
- Allow about **10 GB free disk space** and **8 GB RAM** for Docker.

## 3. Clone the project

Open **PowerShell** and run:

```powershell
cd $HOME
git clone https://github.com/Shital-P276/inferpilot.git
cd inferpilot
```

## 4. Get the model weights and demo images

The large files are **not stored in Git**. Download them from the project's **Releases** page:

1. Open: https://github.com/Shital-P276/inferpilot/releases
2. Download these two files:
   - `inferpilot_checkpoints_iwildcam-20260902T140512Z-1-001.zip` (about 961 MB)
   - `iwildcam_final_holdout_subset.zip` (about 254 MB)
3. Put both `.zip` files in the project folder (`...\inferpilot`).

Then extract them in PowerShell **from the project folder**:

```powershell
# 1) Tier weights -> training\checkpoints\
Expand-Archive -Path .\inferpilot_checkpoints_iwildcam-20260902T140512Z-1-001.zip -DestinationPath .\training\checkpoints -Force
Copy-Item .\training\checkpoints\inferpilot_checkpoints_iwildcam\*_best.pt .\training\checkpoints\ -Force
Remove-Item .\training\checkpoints\inferpilot_checkpoints_iwildcam -Recurse -Force

# 2) Demo images -> data\iwildcam_final_holdout_subset\
Expand-Archive -Path .\iwildcam_final_holdout_subset.zip -DestinationPath .\data\iwildcam_final_holdout_subset -Force
```

Check that the files are in the right place:

```powershell
Get-ChildItem .\training\checkpoints\*.pt | Select-Object Name,Length
(Get-ChildItem .\data\iwildcam_final_holdout_subset\images\*.jpg).Count
```

Expected weights:

```text
iwildcam_fast_mobilenetv3small_best.pt
iwildcam_balanced_resnet18_best.pt
iwildcam_heavy_convnextbase_best.pt
correctness_gate_v2b_best.pt
correctness_gate_v3_best.pt
correctness_gate_v3a_best.pt
```

The image count should be **3556**.

Final layout:

```text
inferpilot\
  training\checkpoints\iwildcam_fast_mobilenetv3small_best.pt
  training\checkpoints\iwildcam_balanced_resnet18_best.pt
  training\checkpoints\iwildcam_heavy_convnextbase_best.pt
  training\checkpoints\correctness_gate_v2b_best.pt
  training\checkpoints\correctness_gate_v3_best.pt
  training\checkpoints\correctness_gate_v3a_best.pt
  router\router_best_model.pkl
  router\router_singleshot_model.pkl
  data\iwildcam_final_holdout_subset\images\37511.jpg
  data\iwildcam_final_holdout_subset\images\28511.jpg
  ...
```

Notes:

- The checkpoint zip contains the three **tier** models. The gateway also needs the three small **gate** checkpoints (`correctness_gate_v2b_best.pt`, `correctness_gate_v3_best.pt`, `correctness_gate_v3a_best.pt`). These are small files and are not inside the checkpoint zip. Get them from the project owner or the same download location, and put them in `training\checkpoints\`.
- `inferpilot_checkpoints_backup.zip` is an old backup of the earlier produce models. You do **not** need it for the iWildCam stack.
- `data\iwildcam_utility_label_subset.zip` is only for training/label generation, not for running the demo.
- If the `demo\` folder is missing from your clone, get it from the project owner; it contains the GUI files.

## 5. Start the services with Docker

In PowerShell, from the `inferpilot` folder:

```powershell
docker compose up --build -d
```

The first build downloads PyTorch/CUDA and can take **10–30 minutes**. Check the services:

```powershell
docker compose ps
docker compose logs -f gateway
```

When the gateway is healthy, press `Ctrl+C` to stop following logs (this does not stop the containers). Check health with:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Open the API docs: http://localhost:8000/docs

Open the monitoring UIs:

- Grafana: http://localhost:3000 — login `admin` / `admin`
- Prometheus: http://localhost:9090

## 6. Open the demo GUI

Keep the Docker stack running. Open a **second PowerShell** window in the project folder and run:

```powershell
py -3 demo\app_v4.py
```

If `py` is not available:

```powershell
python demo\app_v4.py
```

Or double-click:

```text
demo\START_DEMO_V4.bat
```

The demo opens automatically at http://localhost:5000.

### Demo image IDs (V2b gate)

These six images are hand-verified. They are in `data\iwildcam_final_holdout_subset\images\`.

| Category | Image IDs | What the V2b gate does |
|---|---|---|
| HARD | `37511`, `28511`, `36882` | Sends to **Heavy**; Fast alone is wrong |
| EASY | `36312`, `28402`, `12916` | Sends to **Fast/Balanced**; Fast is correct |

In the GUI you can:

- click the matching thumbnail in the filmstrip, or use **Upload** and pick `...\data\iwildcam_final_holdout_subset\images\37511.jpg`
- click the numbered scenario buttons, or press keys `1`–`4`, to auto-pick a HARD/EASY example
- compare strategies (V2b gate vs always_fast vs always_heavy)

## 7. Stop everything

Stop the demo:

- close the demo PowerShell window, or press `Ctrl+C` in it.

Stop the Docker services:

```powershell
docker compose down
```

This keeps Grafana/Prometheus data. To delete that data too:

```powershell
docker compose down -v
```

## 8. Common errors and fixes

### `docker` is not recognized, or "Cannot connect to the Docker daemon"
- Start **Docker Desktop** and wait for **Engine running**.
- Then run `docker version` and `docker compose version` again.

### `port is already allocated` (8000, 8001, 8002, 8003, 9090, 3000)
- An old stack is still running: `docker compose down`
- If port `5000` is busy for the demo, use another port:
  ```powershell
  py -3 demo\app_v4.py --port 5001
  ```

### `could not select device driver "" with capabilities: [[gpu]]`
- The default stack needs an NVIDIA GPU and a working NVIDIA driver.
- Install/update the NVIDIA driver, then enable GPU support in Docker Desktop (WSL 2).
- On a CPU-only machine, the default `docker-compose.yml` will not start. Remove the `deploy:` / GPU reservation blocks from `docker-compose.yml`, or run on a machine with an NVIDIA GPU.

### Gateway exits with `CorrectnessGateNetV2b checkpoint not found`
- The small gate weights are missing. They should be in:
  ```text
  training\checkpoints\correctness_gate_v2b_best.pt
  training\checkpoints\correctness_gate_v3_best.pt
  training\checkpoints\correctness_gate_v3a_best.pt
  ```
- Get those three files from the project owner/download location and put them in `training\checkpoints\`.

### A tier exits with `checkpoint not found`
- The iWildCam weights were not extracted. Re-run the extract command in section 4 and confirm these exist:
  ```text
  training\checkpoints\iwildcam_fast_mobilenetv3small_best.pt
  training\checkpoints\iwildcam_balanced_resnet18_best.pt
  training\checkpoints\iwildcam_heavy_convnextbase_best.pt
  ```

### Demo says "Cannot reach the gateway"
- The Docker stack is not up or is still starting:
  ```powershell
  docker compose ps
  docker compose logs gateway
  Invoke-RestMethod http://localhost:8000/health
  ```

### Demo says "demo_images.json not found"
- Make sure `demo\demo_images.json` exists. It is part of the `demo\` folder.
- If you deleted it, regenerate it against a running stack:
  ```powershell
  py -3 demo\verify_images.py
  ```

### Docker build is very slow or "sending build context" is huge
- After extracting, delete the downloaded `.zip` files, or keep them outside the project folder.
- You can also create a `.dockerignore` file in the project root with:
  ```text
  .git
  venv/
  __pycache__/
  data/
  mlruns/
  mlflow.db
  *.zip
  *.bak
  demo/
  reports/
  monitoring/
  ```
- The first build is still expected to take 10–30 minutes because it downloads PyTorch/CUDA.

### `curl` does not work in PowerShell
- In PowerShell, `curl` is an alias for `Invoke-WebRequest`. Use `curl.exe` or:
  ```powershell
  Invoke-RestMethod http://localhost:8000/health
  ```

### Out of memory / containers restarting
- Give Docker Desktop more RAM (Settings → Resources), at least 8 GB.
- The Heavy model is the largest; close other memory-heavy apps.

## 9. Optional: load tests

If you installed k6, run the example load tests from the project folder:

```powershell
k6 run monitoring\load_test.js
```

Or use the standard-library helper:

```powershell
py -3 demo\demo_load.py --strategy correctness_gate_router --workers 25 --duration 45
```
