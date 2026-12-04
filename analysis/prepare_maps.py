"""Build the common analysis mask, normalized FDG or positive weighted degree."""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import t


def aligned(path, reference, ndim=3):
    image = nib.load(path)
    if len(image.shape) != ndim or image.shape[:3] != reference.shape:
        raise ValueError(f"Unexpected image shape in {path}")
    if not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-5):
        raise ValueError(f"Images must already share the same spatial grid: {path}")
    return image


def mask_data(image):
    values = np.asarray(image.dataobj)
    if values.ndim != 3 or not np.isfinite(values).all() or not np.any(values > 0):
        raise ValueError("Expected a finite 3-D mask with positive support.")
    return values > 0


def common_mask(parent, manifest):
    """Intersect the GM/tractography parent with all BOLD and PET support masks."""
    common = mask_data(parent)
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise ValueError("The input manifest must include at least one record.")
    for row in rows:
        for field in ("bold_support", "pet_valid"):
            common &= mask_data(aligned(manifest.parent / row[field], parent))
    if not common.any():
        raise ValueError("The intersection of the supplied masks is empty.")
    return common.astype(np.uint8)


def normalized_pet(pet, analysis_mask, reference_mask, mapping_valid):
    if np.any(analysis_mask & ~mapping_valid) or not np.isfinite(pet[analysis_mask]).all():
        raise ValueError("PET coverage must be finite throughout the analysis mask.")
    reference = reference_mask & mapping_valid & np.isfinite(pet)
    if not reference.any():
        raise ValueError("The PET normalization region is empty.")
    denominator = pet[reference].mean(dtype=np.float64)
    if denominator <= 0:
        raise ValueError("Mean uptake in the reference region must be positive.")
    result = np.zeros(analysis_mask.shape, np.float32)
    result[analysis_mask] = pet[analysis_mask] / denominator
    return result


def weighted_degree(series, block_size):
    """Sum positive suprathreshold Pearson correlations, excluding self-edges."""
    if block_size < 1 or series.shape[1] < 3 or not np.isfinite(series).all():
        raise ValueError("Use finite voxel series, at least three frames and a positive block size.")
    unit = np.array(series, dtype=np.float32, order="C", copy=True)
    unit -= unit.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(unit, axis=1)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("The analysis mask contains a constant or invalid series.")
    unit /= norms[:, None]
    df = unit.shape[1] - 2
    critical_t = t.isf(.001 / 2, df)
    threshold = critical_t / np.sqrt(critical_t**2 + df)
    weights = np.zeros(len(unit), dtype=np.float64)
    for left in range(0, len(unit), block_size):
        left_rows = slice(left, left + block_size)
        for right in range(left, len(unit), block_size):
            right_rows = slice(right, right + block_size)
            edges = unit[left_rows] @ unit[right_rows].T
            edges[edges <= threshold] = 0
            if left == right:
                edges = np.triu(edges, k=1)
            weights[left_rows] += edges.sum(axis=1, dtype=np.float64)
            weights[right_rows] += edges.sum(axis=0, dtype=np.float64)
    return weights.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mask_cmd = commands.add_parser("mask", help="Build a cohort-wide common mask")
    mask_cmd.add_argument("parent", help="Precomputed GM prior > .1 intersected with tractography coverage")
    mask_cmd.add_argument("manifest", type=Path, help="TSV with bold_support and pet_valid columns")
    pet_cmd = commands.add_parser("pet", help="Normalize common-grid static PET to whole-brain uptake")
    pet_cmd.add_argument("pet")
    pet_cmd.add_argument("mask")
    pet_cmd.add_argument("reference", help="Whole-brain normalization mask")
    pet_cmd.add_argument("valid", help="Record-specific mapping-validity mask")
    degree_cmd = commands.add_parser("degree", help="Compute the unsmoothed weighted-degree map")
    degree_cmd.add_argument("bold", help="Aligned, denoised 4-D BOLD")
    degree_cmd.add_argument("mask")
    degree_cmd.add_argument("--block-size", type=int, default=1024)
    for command in (mask_cmd, pet_cmd, degree_cmd):
        command.add_argument("output", type=Path, help="New .nii or .nii.gz file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    grid = nib.load(args.parent if args.command == "mask" else args.mask)
    if args.command == "mask":
        result = common_mask(grid, args.manifest)
    elif args.command == "pet":
        pet = np.asarray(aligned(args.pet, grid).dataobj, dtype=np.float64)
        result = normalized_pet(pet, mask_data(grid), mask_data(aligned(args.reference, grid)),
                                mask_data(aligned(args.valid, grid)))
    else:
        mask = mask_data(grid)
        bold = np.asarray(aligned(args.bold, grid, ndim=4).dataobj, dtype=np.float32)
        result = np.zeros(grid.shape, np.float32)
        result[mask] = weighted_degree(bold[mask], args.block_size)
    header = grid.header.copy()
    header.set_data_dtype(result.dtype)
    header["descrip"] = {"mask": "Common multimodal mask", "pet": "Whole-brain normalized FDG uptake",
                         "degree": "Positive weighted degree at two-sided p < .001"}[args.command]
    nib.save(nib.Nifti1Image(result, grid.affine, header), args.output)


if __name__ == "__main__":
    main()
