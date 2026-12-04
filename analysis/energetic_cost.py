"""Compute a voxelwise cost map from one aligned wbSUVR and weighted-degree pair."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter


def smooth_in_mask(values, mask, sigma, smoothed_mask):
    numerator = gaussian_filter(
        np.where(mask, values, 0).astype(np.float32), sigma, mode="constant", cval=0
    )
    return (numerator[mask] / smoothed_mask[mask]).astype(np.float64)


def fit_cost(y, x):
    if x.std() == 0:
        raise ValueError("Weighted degree is constant within the mask.")
    z = (x - x.mean()) / x.std(ddof=0)
    design = np.column_stack((np.ones(x.size), z))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ np.array([intercept, slope])
    correlation = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else None
    return residual, {"n_voxels": int(x.size), "intercept": float(intercept),
                      "slope_per_sd_degree": float(slope), "pearson_r": correlation}


def cost_with_fit(pet_image, degree_image, mask_image):
    """Smooth both maps at 4 mm FWHM before fitting the within-mask regression."""
    for image in (pet_image, degree_image):
        if image.shape != mask_image.shape or not np.allclose(image.affine, mask_image.affine):
            raise ValueError("Input volumes must be aligned to the analysis mask.")
    mask = np.asarray(mask_image.dataobj) > 0
    if mask.ndim != 3 or mask.sum() < 3:
        raise ValueError("A 3D mask with at least three voxels is required.")
    pet = np.asarray(pet_image.dataobj, dtype=np.float32)
    degree = np.asarray(degree_image.dataobj, dtype=np.float32)
    if not (np.isfinite(pet[mask]).all() and np.isfinite(degree[mask]).all()):
        raise ValueError("Inputs must have finite values throughout the mask.")

    spacing = nib.affines.voxel_sizes(mask_image.affine)
    sigma = 4.0 / (np.sqrt(8.0 * np.log(2.0)) * spacing)
    smoothed_mask = gaussian_filter(mask.astype(np.float32), sigma, mode="constant", cval=0)
    x = smooth_in_mask(degree, mask, sigma, smoothed_mask)
    y = smooth_in_mask(pet, mask, sigma, smoothed_mask)
    values, fit = fit_cost(y, x)
    residual = np.zeros(mask.shape, dtype=np.float32)
    residual[mask] = values
    header = mask_image.header.copy()
    header.set_data_dtype(np.float32)
    header["descrip"] = "Energetic cost: wbSUVR residual on standardized weighted degree"
    return nib.Nifti1Image(residual, mask_image.affine, header), fit


def residual_image(pet_image, degree_image, mask_image):
    return cost_with_fit(pet_image, degree_image, mask_image)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wbsuvr", help="Whole-brain-normalized PET before additional smoothing")
    parser.add_argument("degree", help="Weighted functional degree before additional smoothing")
    parser.add_argument("mask", help="Common analysis mask on the same grid")
    parser.add_argument("output", type=Path, help="New output .nii or .nii.gz file")
    parser.add_argument("--fit-json", type=Path, help="Also save the within-brain slope and Pearson r")
    args = parser.parse_args()
    if args.output.exists() or (args.fit_json and (args.fit_json.exists() or args.fit_json.resolve() == args.output.resolve())):
        parser.error("Choose a new output file.")
    result, fit = cost_with_fit(nib.load(args.wbsuvr), nib.load(args.degree), nib.load(args.mask))
    nib.save(result, args.output)
    if args.fit_json:
        args.fit_json.write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")
