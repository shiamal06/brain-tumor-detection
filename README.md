# NeuroScan — Brain Tumor Detection & Grad-CAM Viewer

A web application for brain MRI screening and Grad-CAM visual explanation, styled with a dark clinical green interface and a two-step patient workflow:

1. **Step 1 — Patient Registration:** Enter Patient Name, Age, Gender, MRN / Patient ID, Scan Sequence, and Referring Physician.
2. **Step 2 — MRI Scan & Grad-CAM Analysis:** Upload an MRI scan (or pick a sample case), inspect the 3-panel view (**Original MRI**, **Grad-CAM Heatmap**, **Superimposed Overlay**), adjust opacity/threshold/colormap (`JET`, `HOT`, `TURBO`), inspect coordinates via hover/touch crosshair, and print/export a formatted report.

> **Medical Disclaimer:** This project is for **educational and research demonstration only** and must **not** be used for real clinical diagnosis.

---

## Live Demo Mode vs. Real AI Mode

The frontend (`index.html`) automatically detects whether the Flask backend is running:

| Mode | When it happens | How predictions are computed |
| :--- | :--- | :--- |
| **Live VGG16 AI** | `python app.py` is running **and** `best_brain_tumor_vgg16.h5` exists | Trained VGG16 classifier + real `tf.GradientTape` Grad-CAM on `block5_conv3` |
| **Backend Heuristic Demo** | `python app.py` is running without `best_brain_tumor_vgg16.h5` | Server-side intensity/asymmetry heuristic with Gaussian heatmap |
| **Browser Demo Mode** | Opened via GitHub Pages, `start-server.ps1`, or `index.html` directly | Client-side synthetic sample scans and intensity/asymmetry demo heuristic |

The active mode badge is shown in the header of the workstation.

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `index.html` | Self-contained 2-step frontend (Patient Intake → MRI Workstation → Printable Report) |
| `app.py` | Flask server & REST API (`/api/health`, `/api/predict`) |
| `model.py` | VGG16 transfer learning architecture (`Flatten → Dense(256) → Dropout(0.5) → Sigmoid`) |
| `gradcam.py` | Grad-CAM (`block5_conv3`), colormaps, overlay blend, and centroid/area localization |
| `train.py` | Training script with data augmentation, `ModelCheckpoint`, and `EarlyStopping` |
| `requirements.txt` | Python dependencies (`tensorflow`, `opencv-python`, `flask`, etc.) |
| `start-server.ps1` | Zero-install local static server for Windows PowerShell (no Python needed) |
| `open_website.bat` | Opens `index.html` directly in your default browser |
| `run_server.bat` | Convenience launcher for `app.py` on Windows (requires Python) |

---

## Quick Start

### Option A — No Python Needed (Demo Mode)
* **Windows PowerShell local server:**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\start-server.ps1
  ```
  Then open http://localhost:5000/
* Or simply double-click `open_website.bat` / `index.html`.

### Option B — Full Python Backend + Real VGG16 Model
1. Install Python 3.10–3.12 and dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional, for live AI instead of demo mode)* Place MRI images in:
   ```text
   dataset/
     yes/   # tumor-positive MRI scans
     no/    # tumor-negative MRI scans
   ```
   Then train the model:
   ```bash
   python train.py --data_dir dataset --epochs 30 --batch_size 32
   ```
   This saves `best_brain_tumor_vgg16.h5` in the project folder.
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open http://127.0.0.1:5000/

---

## REST API

### `GET /api/health`
Returns server status and whether trained weights are loaded:
```json
{
  "status": "healthy",
  "mode": "vgg16_gradcam",
  "model_loaded": true,
  "input_dimensions": [224, 224, 3],
  "target_layer": "block5_conv3"
}
```

### `POST /api/predict?threshold=0.20&alpha=0.40&colormap=jet`
Accepts `multipart/form-data` with field `file` (or JSON `{ "image": "<base64>" }`). Returns classification label, confidence, latency, anatomical region, centroid/bounding box, and base64-encoded images (`original_image_base64`, `heatmap_base64`, `heatmap_gray_base64`, `overlay_base64`).

---

## Publishing to GitHub & GitHub Pages

1. Create a new empty repository on [GitHub](https://github.com/new) named `brain-tumor-detection` (under `shiamal06`).
2. Push this folder to GitHub (via GitHub website upload, GitHub Desktop, or `git` CLI):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: NeuroScan Brain Tumor Detection web app"
   git branch -M main
   git remote add origin https://github.com/shiamal06/brain-tumor-detection.git
   git push -u origin main
   ```
3. To get a **public website link** (mobile & desktop friendly, Demo Mode):
   - Open `https://github.com/shiamal06/brain-tumor-detection/settings/pages`.
   - Under **Build and deployment**, set **Source** to **Deploy from a branch**.
   - Choose branch **`main`** and folder **`/ (root)`**, then click **Save**.
   - After ~1 minute, your site is live at:
     **https://shiamal06.github.io/brain-tumor-detection/**

---

## License
MIT License — see [LICENSE](LICENSE).
