# Source and redistribution notes

The project authors retain the choice of license for their own work. No project-wide open-source license has been selected in this release. Third-party components retain their original terms.

| Component | Scope |
|---|---|
| SwinUNETR / MONAI and PyTorch | Installed dependencies for the deep-learning branch. See the [MONAI](https://github.com/Project-MONAI/MONAI) and [PyTorch](https://github.com/pytorch/pytorch) projects. |
| SuPreM | Upstream pretrained encoder used to initialize the A510 research model. The upstream project lists [CC BY-NC-ND 4.0](https://github.com/MrGiovanni/SuPreM/blob/main/LICENSE). This source package contains no SuPreM or fitted A510 weights. |
| PyRadiomics | Used for feature extraction. The extraction examples/settings are accompanied by its [BSD license](../THIRD_PARTY_LICENSES/PyRadiomics-BSD-3-Clause.txt). |
| Figure layout audit helper | Included in the rendering modules. See [upstream attribution and license](../THIRD_PARTY_LICENSES/README.md). |

The fitted clinical KNN contains training observations and labels. The SHAP background also contains individual training-derived feature vectors. Keep those files and the subject-derived habitat references within the deploying institution's authorized environment. The asset verification helper reads local files and has no download endpoint.
