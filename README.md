# AHEVPC — Adaptive Histogram Equalization (AHEVPC)

**Adaptive Histogram Equalization with Visual Perception Consistency**

Reference/implementation of: **Yuan & Dai, Information Sciences 668 (2024) 120525**

https://github.com/Shaggy-con/AHVPC_app-computer-vision-.git
---

## Quick Start (Mac/Linux + VS Code)

This project runs as a simple **Flask** web app.

### 1) Create & activate venv
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Run
```bash
python app.py
```

Open:
- http://localhost:5000

---

## Quick Start (Windows + VS Code)


```bash
# 1. Extract zip, open folder in VS Code  (File → Open Folder)

# 2. Open terminal  Ctrl + `
python -m venv venv
venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run
python app.py

# 5. Open browser
http://localhost:5000
```

> **Note:** During Python install, check **"Add Python to PATH"**.  
> If `venv\Scripts\activate` fails, run PowerShell as Administrator and execute `Set-ExecutionPolicy RemoteSigned`, then try again.

---

## How to Use

1. **Upload** any `.jpg` or `.png` image — colour or grayscale — by drag & drop or click
2. **Adjust** the two parameters if needed (defaults work well for most images)
3. Click **Enhance Image** (or press `Enter`)
4. Results appear below automatically:
   - Quality metric scores vs original
   - Side-by-side before/after comparison
   - All 8 pipeline step images
   - Histogram evolution and analysis charts
   - Comparison against 7 baseline methods with metrics

---

## Parameters

Only two parameters are exposed — the two that meaningfully affect output:

| Parameter | Default | Effect |
|-----------|---------|--------|
| **Target Brightness (It)** | 127 | Sets the target output mean brightness. Lower = darker output, higher = brighter. The most impactful setting — adjust based on your image content. |
| **Sigma σ** | 30 | Controls how aggressively the algorithm moderates the brightness correction for extreme-exposure images. Higher σ = more images get the full correction applied. |

All other algorithm parameters (α, a, b) are fixed at paper defaults (1.0, 2, 5) and do not need changing.

---

## Project Architecture

```
ahevpc_app/
│
├── app.py                       ← Flask web server & API route
│
├── src/
│   ├── histogram_correction.py  ← Person 1: Phase 1 Steps 1–4
│   ├── visual_enhancement.py    ← Person 2: Phase 1 Steps 5–8 + Phase 2
│   └── quality_evaluation.py   ← Person 3: Phase 3 metrics + baselines
│
├── templates/
│   └── index.html               ← Frontend (single-page, no framework)
│
├── uploads/                     ← Temporary upload storage (auto-created)
├── results/                     ← Results storage (auto-created)
└── requirements.txt
```

### Module Responsibilities

| Module | Person | Formulas | Responsibility |
|--------|--------|----------|----------------|
| `histogram_correction.py` | Person 1 | F1–F6 | Mean normalized histogram, gamma traversal (γ₁), initial adjustment (hist1), detail protection (γ₂, hist2) |
| `visual_enhancement.py` | Person 2 | F7–F14 | Brightness bias (δ₁/δ₂), Gaussian weighting (ω), Rg visual restriction, final equalization, colour HSV pipeline |
| `quality_evaluation.py` | Person 3 | F15–F17 | NIQE, PIQE, MCMA metrics, 7 baseline methods, batch processing |

---

## Algorithm — 8 Steps

The app implements the official algorithm from Section 4 of the paper:

| Step | Formula | Description |
|------|---------|-------------|
| 1 | F1 | Compute mean normalized histogram: `hist = h × L` |
| 2 | F2, F3, F4 | Traverse γ ∈ [0.001, 1] to find γ₁ → `hist1 = hist^γ₁` |
| 3 | F6 | Compute secondary gamma: `γ₂ = α × (1 − γ₁)` |
| 4 | F5 | Apply γ₂ only to small data (hist < 1) → `hist2` |
| 5 | F9, F10, F11 | Compute bias δ₁/δ₂ and weighting factor ω |
| 6 | F7, F8 | Apply ω-weighted bias to restore mean target → `hist3` |
| 7 | F12, F13, F14 | Rg curve clipping: `hist4 = min(hist3, a×Rg+b)` |
| 8 | — | Equalize `hist4` → enhanced output image |

**Colour images** are processed in HSV space — only the V (brightness) channel is enhanced, hue and saturation are preserved exactly.

---

## Quality Metrics

| Metric | Formula | Direction | Description |
|--------|---------|-----------|-------------|
| **NIQE** | F15 | ↓ lower is better | Naturalness — Mahalanobis distance from natural image statistics |
| **PIQE** | F16 | ↓ lower is better | Perception — no-reference distortion measure using MSCN blocks |
| **MCMA** | F17 | ↑ higher is better | Contrast quality — combines dynamic range, histogram shape, pixel uniformity |

---

## Baseline Methods Compared

| Method | Reference | Description |
|--------|-----------|-------------|
| HE | — | Standard histogram equalization |
| ESIHE | Ref [28] | Exposure-based sub-image HE |
| WHE | Ref [30] | Weighted histogram equalization |
| AGC | Ref [32] | Adaptive gamma correction |
| RDST | Ref [33] | Ramp distribution slant thresholding |
| SMBSF | Ref [24] | Sensitivity model-based sigmoid function |
| BPGLA | Ref [26] | Brightness preserving gamma & logarithmic approach |

---

## Paper Reference Values (Table 1)

Expected AHEVPC scores on the paper's test images:

| Image | NIQE ↓ | PIQE ↓ | MCMA ↑ |
|-------|--------|--------|--------|
| Swan  | 5.72 | 34.78 | 0.68 |
| Marsh | 4.85 | 26.55 | 0.74 |
| House | 2.29 | 31.07 | 0.68 |
| Woman | 5.26 | 32.92 | 0.75 |
| **Avg** | **4.53** | **31.33** | **0.71** |

---

## Dependencies

```
flask>=3.0.0
numpy>=1.24.0
opencv-python>=4.8.0
matplotlib>=3.7.0
scipy>=1.11.0
scikit-image>=0.22.0   # for SSIM metric
```


---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'cv2'` | `pip install opencv-python` |
| `venv\Scripts\activate` not recognized | Run PowerShell as Admin, execute `Set-ExecutionPolicy RemoteSigned` |
| Page loads but Enhance does nothing | Check the terminal for Python errors |
| Very slow processing | Normal for first run — subsequent runs are faster |
