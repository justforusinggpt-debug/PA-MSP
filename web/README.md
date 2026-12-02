# Self-hosted PA-MSP research interface

The browser, case queue and prediction reports belong to the operator's own deployment. Each submitted job calls the same `predict_case.py` used by the command line. The service processes one case at a time. The browser sends all requests to its own origin; the server reads its local weights and runs the local Python interpreters.

## 1. Start the service on your own Linux server

Install the model assets and the two inference environments as described in [the model deployment guide](../docs/deployment.md). Set `PA` to the absolute path of **your** PA data directory. The structure below uses `PA_project_code/PA-MSP` for the repository and `references` for the private, side-specific **20-channel** JSON references. Set the variables to match your installation.

```bash
PA="$HOME/PA"
cd "$PA/PA_project_code/PA-MSP"
conda activate suprem38
DL_PYTHON="$(command -v python)"
conda activate habitat
HABITAT_PYTHON="$(command -v python)"

"$HABITAT_PYTHON" web/server.py \
  --data-dir "$PA/web-data" \
  --left-reference "$PA/references/left_reference_20ch.json" \
  --right-reference "$PA/references/right_reference_20ch.json" \
  --habitat-python "$HABITAT_PYTHON" \
  --dl-python "$DL_PYTHON" \
  --device cuda:0 --port 8080
```

The service runs the CLI asset and bilateral-reference checks before accepting uploads. Supply v3 references constructed with within-ROI min–max scaling. The terminal prints the local URL, username `pa` and a random password for this session. Keep that terminal open. For CPU inference, use `--device cpu`. For scores without figures use `--dl-visuals none --no-shap`. See `python web/server.py --help` for all paths and options. The web service runs with Python 3.9. XLSX upload uses the habitat environment’s `openpyxl`.

## 2. Connect from your workstation

Forward a local port over SSH to **your own account and server**. The command below uses example SSH variables; replace both values.

```bash
SSH_USER=your_login
SSH_HOST=your_server
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 "$SSH_USER@$SSH_HOST"
```

Open `http://127.0.0.1:8080` on the workstation and enter the username/password printed by the server. If the workstation's port 8080 is busy, change the first 8080 in the forwarding argument to 8888 and visit `http://127.0.0.1:8888`. For a browser on the server itself, open the loopback URL directly. Each operating user should use a separate private data directory, service port and SSH tunnel. The server binds exclusively to IPv4 loopback. The login grants access to all cases in that instance.

## 3. Submit and retrieve a case

1. Enter a study ID and upload an arterial-phase NIfTI and separate left/right **binary whole-gland** masks on the same CT grid. The UI accepts `.nii` or `.nii.gz`. An imaging file can be up to 1 GiB.
2. Enter the four clinical values in the form or upload a single-row CSV/XLSX (up to 8 MiB). The template contains the header. Use serum uric acid in µmol/L, the dimensionless albumin/globulin ratio, and serum potassium and phosphorus in mmol/L.
3. Submit the case. The report displays the three UPA scores, the 2:4:4 weighted score and the class at the model's full-precision threshold. Figure tabs display the SHAP, Grad-CAM and IG outputs generated for that case. The downloads tab lists available research artifacts. A failed inference has a failed status and no score.
4. Retrieve previous reports from the history page. Reruns are written to separate run directories; the site displays the latest completed submission. Deleting a case through the site removes its uploads, results and runs from this instance.

Data stay under `--data-dir`, outside the Git checkout. Each case directory contains the input files, persistent job status and `runs/<run-id>/` with the CLI log and original result files. Interrupted jobs are marked failed after restart and can be resubmitted. Queued jobs resume in the local service. Rotate the login by restarting the instance.

The image-upload route builds three habitats from 19 voxel feature maps plus CT intensity and maps them to the side-specific references. See [verification](../docs/verification.md) for the reference-case results and the scope of end-to-end testing.
