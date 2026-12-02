# Installation and single-case inference

Use a Linux server under your control. Run commands from the repository root. The web and CLI use exactly the same frozen asset directory.

## Environments

1. In the Python 3.9 environment (`habitat` in the examples), install NumPy and the original PyRadiomics 3.1.0 build compatible with that interpreter and OS. A compiled build may be needed. Then install the remaining dependencies with `python -m pip install -r model/pa_msp_deployment/requirements-habitat.txt`. Use SHAP 0.46.0 for the ExtraTrees explainer.
2. In a separate Python 3.8 environment (`suprem38`), install the compatible PyTorch 1.11.x and MONAI 0.9.x runtime and the dependencies listed in `model/pa_msp_deployment/requirements-dl.txt`. The archived inference environment used a CUDA 11.3 build. Keep the interpreter paths for both environments.
3. Set `PA` to your own absolute project directory and install the authorized private assets with the helper described in the README. Use the corresponding private left/right 20-channel reference files. See [habitat setup](habitats.md) when building them.

```bash
cd "$PA/PA_project_code/PA-MSP"
conda activate suprem38
export PA_DL_PYTHON="$(command -v python)"
conda activate habitat
export PA_HABITAT_PYTHON="$(command -v python)"
MODEL="$PWD/model/pa_msp_deployment"
"$PA_HABITAT_PYTHON" "$MODEL/predict_case.py" --check-assets --dl-python "$PA_DL_PYTHON"
```

## Predict one case

```bash
CASE_ID=CASE001
"$PA_HABITAT_PYTHON" -u "$MODEL/predict_case.py" \
  --case "$PA/new_cases/$CASE_ID" \
  --output-dir "$PA/results" \
  --dl-python "$PA_DL_PYTHON" --device cuda:0 \
  --left-habitat-reference "$PA/references/left_reference_20ch.json" \
  --right-habitat-reference "$PA/references/right_reference_20ch.json" \
  --voxel-params "$MODEL/configs/config19.yaml" \
  --roi-params "$MODEL/configs/exampleCT.yaml"
```

Use `--device cpu` for a CPU run. To compute scores without explanation plots, add `--dl-visuals none --no-shap`. Use new output locations for a replay. Keep private results outside the repository.

## Outputs

Open `$PA/results/$CASE_ID/PA_MSP_result.json` or `PA_MSP_score.csv` in that case directory. Save the per-side habitat assignments and QC, extracted radiomics features and model scores together. The UPA score classifies the patient as UPA or BPA; the classifier does not identify a gland for surgery.
