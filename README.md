# PA-MSP

PA-MSP is a research inference pipeline for unilateral versus bilateral primary aldosteronism (UPA and BPA). It uses arterial-phase adrenal CT, left and right adrenal masks, and four clinical variables. The web interface runs on **your own server**. Its browser requests, file uploads, job queue, model execution and outputs all use that deployment. The website has no central prediction service or author-operated endpoint.

## 1 · Try the fusion without model assets

Run the following from the repository root with Python. The three numbers are synthetic UPA scores.

```bash
python model/pa_msp_deployment/fusion_score.py --clinical 0.2 --radiomics 0.6 --dl 0.7
python -m unittest discover -s tests -p test_fusion.py
```

PA-MSP = 0.20 × clinical KNN + 0.40 × radiomics ExtraTrees + 0.40 × A510. The example gives **0.56 (UPA)**. Classification uses the unrounded score and the fixed threshold **0.37280027433815255** with equality assigned to UPA.

## 2 · Install on your server

Keep the repository under your PA project’s `PA_project_code/PA-MSP` directory. Store patient cases, bilateral references, uploads and results outside the Git checkout. With `PA` set to **your own** PA data directory, the examples assume:

```text
$PA/
  PA_project_code/PA-MSP/     # this repository
  private_assets/original/    # private assets/ from an authorized deployment
  references/                # left_reference_20ch.json and right_reference_20ch.json
  new_cases/CASE001/          # inputs
  results/                   # CLI output
  web-data/                  # private site data
```

Use Python 3.9 for the habitat, radiomics and clinical pipeline, with the packages in `model/pa_msp_deployment/requirements-habitat.txt`. Use a second environment with Python 3.8, PyTorch 1.11.x and MONAI 0.9.x for A510. Select the PyTorch build for the host CUDA driver or CPU. See [installation and inference](docs/deployment.md).

The release includes the inference code, the architecture, extraction parameters and a list of 38 feature definitions. Full inference also requires the original fitted models, scaler, SHAP background and the two matching 20-channel references. Authorized operators install the private files locally:

```bash
cd "$PA/PA_project_code/PA-MSP"
python tools/prepare_private_assets.py --source "$PA/private_assets/original" --install
```

## 3 · Prepare a case

Use a study ID as the case folder name. Place `ct.nii.gz`, `left_roi.nii.gz`, `right_roi.nii.gz` and either `clinical.csv` or `clinical.xlsx` in that folder. The left and right masks must share the CT grid. Record serum uric acid (µmol/L), albumin/globulin ratio, potassium (mmol/L) and phosphorus (mmol/L) in the column names of the [clinical template](model/pa_msp_deployment/clinical_template.csv).

## 4 · Run the CLI or the website

The [CLI instructions](docs/deployment.md) cover single-case prediction and optional dense voxel export. The [self-hosted website guide](web/README.md) covers startup, connecting to your server, uploading one case and retrieving results. Both paths use **the same model entry point**. `PA_MSP_result.json` contains the three modality scores, fused UPA score, fixed threshold and predicted subtype.

## 5 · Inspect the methods and checks

| Directory | Contents |
|---|---|
| `model/pa_msp_deployment/` | Voxel extraction, K-means habitat alignment, 38-feature extraction, branch scoring and fusion |
| `model/architecture/` | A510 classifier definition and its frozen research configuration |
| `model/gradcam/`, `model/ig/`, `model/radiomics_shap/` | Deep-learning and patient-level radiomics interpretation |
| `web/` | Browser UI, local prediction queue and self-hosted HTTP server |
| `tools/`, `tests/` | Private asset verification and reproducibility checks |

See [habitat channel definitions and reference construction](docs/habitats.md), [validation scope](docs/verification.md), the [radiomics feature key](docs/radiomics_38_features.csv) and [third-party notices](docs/third-party.md). This release covers inference with the selected models. It does not distribute individual training records, fitted weights or the original model-search data.
