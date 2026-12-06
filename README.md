# PS1: Parking Bay Occupancy Checker

An end-to-end computer vision web application for parking lot operators to verify bay availability from cropped bay snapshots, handle outdoor shadows and specular sun glare, enforce strict image validation, and allow instant manual overrides with real-time KPI recalculation.

---

## Architecture

```
parking-bay-checker/
├── backend/
│   ├── main.py              # FastAPI server, PIL validation, batch API, static UI serving
│   ├── model.py             # MobileNetV3-Small classifier + uncertainty band + CPU inference
│   ├── preprocessing.py     # LAB-CLAHE shadow normalization + specular glare detection
│   ├── train_and_eval.py    # Synthetic dataset generator, training loop, held-out evaluation
│   ├── weights/
│   │   └── bay_classifier.pth
│   └── requirements.txt
├── frontend/
│   ├── index.html           # Operator dashboard (Tailwind CSS)
│   └── app.js               # Drag-and-drop upload, live filters, instant label override, JSON export
├── demo_held_out_data/      # 9 ready-to-upload held-out test files (8 images + 1 invalid file)
└── README.md
```

### Request & Inference Flow
1. **Strict Per-File Validation (`backend/main.py`):** Every uploaded file is checked independently via `PIL.Image.open()` + `.verify()`, followed by pixel decoding (`.load()`) and dimension validation (`>= 32x32` px). Corrupted payloads or non-images are reported in `errors` without failing valid files in the batch.
2. **Shadow & Glare Preprocessing (`backend/preprocessing.py`):** Valid images are resized to `128x128` RGB, converted to CIE `LAB`, analyzed for specular glare, and enhanced via CLAHE on the `L` channel.
3. **Uncertainty-Aware Classification (`backend/model.py`):** A lightweight `MobileNetV3-Small` binary classifier predicts $P(\text{occupied})$ on CPU:
   - $P(\text{occupied}) \ge 0.75 \rightarrow$ **`occupied`**
   - $P(\text{occupied}) \le 0.25 \rightarrow$ **`empty`**
   - $0.25 < P(\text{occupied}) < 0.75 \rightarrow$ **`uncertain`**
4. **Interactive Operator Review (`frontend/`):** Displays color-coded bay cards, confidence bars, glare flags, live KPI totals, filtering, instant 3-way manual correction (`Occupied` | `Empty` | `Uncertain`), and audit JSON export (`corrected_occupancy_report.json`).

---

## How Shadows & Sun Glare Are Handled

Outdoor parking lot cameras suffer from two opposing failure modes: **hard cast shadows** (from adjacent buildings, trees, or neighboring SUVs) and **intense specular sun glare** (blown-out reflections off windshields, hoods, or wet asphalt).

1. **LAB Color Space + CLAHE Shadow Normalization:**
   - Raw RGB mixes color and brightness across all three channels. Converting to **CIE LAB** isolates luminance (`L`) from chrominance (`a`, `b`).
   - Applying **CLAHE** (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))`) exclusively to the `L` channel boosts local contrast inside dark shadow regions without clipping sunlit regions or distorting vehicle paint colors. Harsh diagonal shadow boundaries flatten out while structural edges (roof lines, windshields, bay paint markings) remain crisp.
2. **Specular Glare Detection & Safety Routing:**
   - Before CLAHE alters luminance, the preprocessor measures the **glare ratio**: the percentage of pixels with `L > 240` and low HSV saturation (`S < 45`), indicating washed-out specular highlights rather than brightly painted cars.
   - If the glare ratio exceeds **30%** (`glare_ratio > 0.30`) and the model's probability is borderline ($0.12 \le P(\text{occupied}) \le 0.88$), the system annotates the bay thumbnail with a `"Glare detected"` banner, sets `glare_warning: true`, and safely routes the prediction to **`uncertain`** so a human operator verifies the bay rather than trusting a washed-out prediction.

---

## Setup & Running Locally

```bash
git clone https://github.com/AarohSolanki/Parking-Bay-Occupancy-Checker.git
cd Parking-Bay-Occupancy-Checker

# 1. Create virtual environment and install dependencies (Python 3.10–3.12 recommended)
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. (Optional) Re-train model & regenerate held-out evaluation + demo data
python -m backend.train_and_eval

# 3. Start the FastAPI server (serves API + Frontend on port 8000)
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser and click **"Load Demo Held-Out Batch"** (or drag and drop the files from `demo_held_out_data/`).

---

## Held-Out Evaluation Report

To ensure genuine generalization testing, training used `standard`, `overcast`, and `moderate_shadow` lighting only (`1,440` training crops + `240` seen-condition validation crops; best validation accuracy: **100.00%**). The held-out test suite (`360` crops) consists strictly of **unseen** camera/lighting conditions: `held_out_clear`, `held_out_harsh_diagonal_shadow`, `held_out_intense_glare`, and `held_out_dark_car_shadow`.

### Summary Metrics
- **Total Held-Out Samples:** `360`
- **Confident Predictions (`occupied` or `empty`):** `270`
- **Routed to Operator Review (`uncertain`):** `90`
- **Confident Accuracy (excluding `uncertain`):** **92.22%**
- **Raw Binary Argmax Accuracy ($P \ge 0.5$):** **82.50%**

### Confusion Matrix (With Uncertainty Band & Glare Routing)

| True \ Predicted | `occupied` | `empty` | `uncertain` |
| :--- | :---: | :---: | :---: |
| **`occupied`** | 132 | 14 | 34 |
| **`empty`** | 7 | 117 | 56 |

### Binary Argmax Confusion Matrix ($P \ge 0.5$)

| True \ Predicted | `occupied` | `empty` |
| :--- | :---: | :---: |
| **`occupied`** | 149 | 31 |
| **`empty`** | 32 | 148 |

### Breakdown by Unseen Lighting Condition

| Condition | Samples | Correct | Uncertain | Misclassified | Glare Flagged | Confident Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `held_out_clear` | 90 | 90 | 0 | 0 | 0 | 100.0% |
| `held_out_harsh_diagonal_shadow` | 90 | 90 | 0 | 0 | 0 | 100.0% |
| `held_out_intense_glare` | 90 | 38 | 51 | 1 | 19 | 97.4% |
| `held_out_dark_car_shadow` | 90 | 31 | 39 | 20 | 0 | 60.8% |

### Highlighted Edge Cases
- **Glare-Induced Uncertainty Case (`held_out_intense_glare`):** Sample `#186` (true label: `occupied`) had specular glare ratio **31.9%** (> 30% threshold) with $P(\text{occupied}) = 0.2768$. The glare safety check flagged `"Glare detected"` and routed it to **`uncertain`** instead of risking an automated miscount.
- **Dark-Car-in-Shadow Error Case (`held_out_dark_car_shadow`):** Sample `#271` (true label: `occupied`) was a matte-black vehicle parked on dark wet asphalt inside a deep shadow, yielding $P(\text{occupied}) = 0.2248$ and predicted **`empty`**. This deliberate edge case is exported into `demo_held_out_data/` to demonstrate instant manual correction in the operator UI.

### Exported Demo Held-Out Batch (`demo_held_out_data/`)

| Filename | True Label | Condition | Model Prediction | Confidence | Glare Warning |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `bay_01_occupied_clear.jpg` | `occupied` | `held_out_clear` | `occupied` | 100.0% (`P=1.000`) | No |
| `bay_02_occupied_shadow_clahe.jpg` | `occupied` | `held_out_harsh_diagonal_shadow` | `occupied` | 100.0% (`P=1.000`) | No |
| `bay_03_occupied_clear_2.jpg` | `occupied` | `held_out_clear` | `occupied` | 100.0% (`P=1.000`) | No |
| `bay_04_empty_clear.jpg` | `empty` | `held_out_clear` | `empty` | 100.0% (`P=0.000`) | No |
| `bay_05_empty_clear_2.jpg` | `empty` | `held_out_clear` | `empty` | 100.0% (`P=0.000`) | No |
| `bay_06_empty_shadow_clahe.jpg` | `empty` | `held_out_harsh_diagonal_shadow` | `empty` | 99.9% (`P=0.001`) | No |
| `bay_07_glare_uncertain.jpg` | `occupied` | `held_out_intense_glare` | `uncertain` | 79.3% (`P=0.207`) | Yes |
| `bay_08_dark_car_shadow_edge.jpg` | `occupied` | `held_out_dark_car_shadow` | `empty` | 88.2% (`P=0.118`) | No |
| `invalid_test.jpg` | `invalid` | `corrupted_text_payload` | Rejected (Validation Error) | - | - |
