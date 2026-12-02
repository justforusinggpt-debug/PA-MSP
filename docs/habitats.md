# Voxel features and H1–H3 reference alignment

Each voxel in one whole-adrenal mask contributes **20 values**. Columns 1–19 are the voxel-based PyRadiomics maps specified by `config19.yaml`, in the locked feature-name order. Column 20, `ct_voxel_intensity`, is the intensity of the **same voxel in the supplied preprocessed CT**, before the K-means feature scaling. Supply the same CT intensity preprocessing used for modeling. A displayed gray level from a screenshot or windowed viewer is unsuitable for this input.

Scale each of the 20 channels to [0, 1] across the voxels **within that patient’s adrenal ROI, separately for each side**. A constant channel contributes zero. For the reference gland, average these scaled vectors within each original H1, H2 and H3 mask. For a new gland, calculate its own per-channel minima and maxima, run three-cluster K-means on its scaled vectors, and assign the three centers to the ipsilateral reference centers by minimum total squared distance. This preserves the reference label order when K-means returns clusters in an arbitrary order.

## Build the two private references

Each side requires the reference study’s CT and the corresponding historical labeled habitat mask (background 0, H1/H2/H3 = 1/2/3). Verify the anatomical left/right orientation and the original side assignment. Retain the historic anchors. A new volunteer cannot substitute for the trained model’s reference. Keep the resulting JSONs outside the public repository.

```bash
mkdir -p "$PA/references"
MODEL="$PA/PA_project_code/PA-MSP/model/pa_msp_deployment"
for side in left right; do
  "$PA_HABITAT_PYTHON" "$MODEL/habitat.py" make-reference \
    --image "$PA/reference_patient_1/ct.nii.gz" \
    --anchor-habitats "$PA/reference_patient_1/${side}_habitats.nii.gz" \
    --voxel-yaml "$MODEL/configs/config19.yaml" \
    --side "$side" --scaling within-roi-minmax --seed 873 --n-init 20 \
    --reference "$PA/references/${side}_reference_20ch.json" || break
done
```

The prior deployment’s 19-channel JSONs lack CT intensity and use a different scaling scheme. Use the 20-channel, within-ROI min–max references with this version. Region-level feature extraction uses a different file, `exampleCT.yaml`, for the selected 38 left–right radiomics differences.

## Optional dense NPY export

Full-case inference extracts voxel values directly. To save a dense array and its channel and grid metadata:

```bash
"$PA_HABITAT_PYTHON" "$MODEL/export_voxel_features.py" \
  --image "$PA/new_cases/CASE001/ct.nii.gz" \
  --mask "$PA/new_cases/CASE001/left_roi.nii.gz" \
  --voxel-yaml "$MODEL/configs/config19.yaml" --output-dir "$PA/results/CASE001_left_voxels"
```

The output is `voxels.npy` (Z × Y × X × 20, float32, zero outside the ROI), `voxels_feature_names.txt` and `voxels_complete.json`. Historical extraction stored 19 maps and supplied the center-voxel CT intensity separately at clustering. The new export stores the same 20 inputs together. A dense array can be large. The case predictor extracts only masked voxel values in memory when reading CT directly.
