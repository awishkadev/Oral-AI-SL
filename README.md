# Oral-AI SL

**An explainable, bilingual (English / Sinhala) AI tool for oral cancer screening in Sri Lanka.**

Final-year project, BSc (Hons) Computer Science with Artificial Intelligence, NIBM Kandy Innovation Centre.
Author: H.M. Awishka Devindi Herath (KIC-BSCCSAI-251P-048). Supervisor: Prof. Y.P.R.D. Yapa.

> **Research prototype. Not a diagnostic tool.** Accuracy on held-out patients was only about 50 to 60%, and the tool has never been tested by clinicians. Every result must be reviewed by a qualified clinician.

## What it does

The app takes a photo of the oral cavity plus five patient details (age, sex, smoking, betel quid chewing, alcohol) and predicts one of four classes:

| Class | Meaning |
|---|---|
| Healthy | no lesion |
| Benign | non-cancerous lesion |
| OPMD | oral potentially malignant disorder |
| OCA | oral cancer |

It also shows:
- the class probabilities and a low-confidence warning,
- a **LayerCAM** heat-map ("AI attention"), which is indicative only and not proof of how the model reasons,
- a short caption in **English or Sinhala** (switch in the sidebar),
- a **Clinician review** tab where a clinician agrees or corrects the prediction; decisions are saved to a local `corrections_log.csv`, shown in the **Review log** tab.

## Model

- Image branch: EfficientNet-B4 (timm), 320 x 320 input, 1,792 features projected to 128.
- Metadata branch: a linear projection of the 5 patient details to 128.
- Intermediate (feature-level) fusion: both are concatenated (256) and passed to a small head (256 to 64 to 4 classes). The image backbone is frozen during fusion training.
- Trained on the Peradeniya oral lesion dataset with a **patient-level** split (499 / 107 / 108 patients for train / validation / test).

## Results (held-out test patients, 461 images from 108 patients)

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| Image only | 0.495 | 0.425 | 0.727 |
| Fusion (the model used in this app) | 0.599 | 0.534 | 0.791 |
| Fusion, a second run (seed 0) | 0.579 | 0.467 | |
| Fusion with metadata set to zero | 0.505 | 0.419 | |

The accuracy gain from metadata is supported by a paired test (McNemar, 73 versus 34 images, p = 0.0002), but the macro-F1 gain is not firmly established (bootstrap 95% interval from -0.032 to +0.100), and results vary between runs. Only 27 test images are OCA, so results for that class are unstable.

## Limitations

- Modest accuracy; not clinically usable.
- Single-hospital dataset, no external validation.
- Very few OCA images.
- Heat-maps are only partly lesion-centred and are not validated by clinicians.
- No clinician usability study; Sinhala captions have not been reviewed by a clinician or a professional translator.
- Confidence values are not calibrated.

## Run the app

1. Install Python 3.10 or newer, then:

   ```bash
   pip install -r requirements.txt
   ```

2. Put these files in the same folder as `app.py`:
   - `captions.json` and `meta_stats.json` (included in this repo)
   - `fusion_best.pth` (model weights, **not in the repo because of file size**): download from **<ADD YOUR DRIVE LINK HERE>**

3. Start the app:

   ```bash
   streamlit run app.py
   ```

   It opens at http://localhost:8501. The app runs locally on CPU; photos are not sent anywhere.

## Data

The dataset is **not included**. It comes from Piyarathne et al. (2024), Oral Oncology 156, 106946 (3,000 mobile phone photos, 714 patients; see the reference list in the project report). Access is restricted (Zenodo) and the licence is CC BY-NC-ND 4.0, so no dataset images, labels or patient records are shared in this repository. Please request access from the dataset authors.

## Disclaimer

This software is for research and education only. It is not a medical device and must not be used to diagnose or make treatment decisions.
