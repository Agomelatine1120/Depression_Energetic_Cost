# Depression Makes the Brain's Somato-cognitive Action Network Metabolically Expensive

Core analysis code for a study of major depressive disorder using simultaneous FDG-PET and resting-state fMRI.

| Figure | Analysis | Code |
| --- | --- | --- |
| 1 | Voxelwise energetic cost and healthy-control comparisons | [Prepare maps](analysis/prepare_maps.py) · [Fit cost](analysis/energetic_cost.py) · [Compare controls](analysis/healthy_controls.py) |
| 2a–e, 2g | Group contrasts, cluster inference and functional connectivity | [Group models and networks](analysis/group) |
| 3–4 | Symptom associations and response to transcranial magnetic stimulation | [ROI measures, clinical models and prediction](analysis/clinical) |

Install the Python packages with `python -m pip install -r requirements.txt`. Voxelwise group analysis also requires MATLAB with SPM25 and AFNI.

Supply registered PET, denoised BOLD, masks and the tables required for each analysis. Each Python script lists its arguments with `--help`. To fit an individual cost map from unsmoothed whole-brain-normalized FDG uptake and weighted degree on the same grid, run

```sh
python analysis/energetic_cost.py wbsuvr.nii.gz degree.nii.gz mask.nii.gz cost.nii.gz
```

The pooled MDD–control unthresholded T-map is available on [NeuroVault](https://neurovault.org/images/1089293/).
