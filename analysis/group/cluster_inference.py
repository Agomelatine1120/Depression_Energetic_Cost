"""Apply the study's model-specific AFNI cluster correction to an SPM25 fit."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from scipy import ndimage, stats
from scipy.io import loadmat


def run_afni(args, cwd):
    env = dict(os.environ, OMP_NUM_THREADS="3", AFNI_CLUSTSIM_MEGA="NO", AFNI_AUTOGZIP="NO")
    run = subprocess.run(args, cwd=cwd, env=env, text=True, capture_output=True)
    command = Path(args[0]).name
    (cwd / (command + ".log")).write_text(run.stdout + "\n" + run.stderr)
    if run.returncode:
        raise RuntimeError(f"{command} failed. See {cwd / (command + '.log')}")
    return run.stdout


def infer_extent(model, mask_path, out, temp, n):
    image = nib.load(mask_path)
    mask = np.asarray(image.dataobj) > 0
    residuals = []
    for i in range(1, n + 1):
        res = nib.load(model / f"Res_{i:04d}.nii")
        if res.shape != mask.shape or not np.allclose(res.affine, image.affine):
            raise ValueError("Residual and model mask grids differ.")
        data = np.asarray(res.dataobj, dtype=np.float32).copy()
        if not np.isfinite(data[mask]).all():
            raise ValueError("Nonfinite residual in the model mask.")
        data[~mask] = 0  # SPM native residuals store NaN outside the mask.
        path = temp / f"res_{i:04d}.nii"
        nib.save(nib.Nifti1Image(data, image.affine), path)
        residuals.append(path)
    bucket = temp / "residuals.nii.gz"
    run_afni(["3dbucket", "-prefix", bucket, *residuals], out)
    stdout = run_afni(["3dFWHMx", "-mask", mask_path, "-input", bucket, "-acf", "empirical_acf.1D"], out)
    lines = [line for line in stdout.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    params = lines[-1].split()
    if len(params) != 4:
        raise ValueError("Expected mixed-ACF parameters a, b, c and FWHM.")
    a, b, c, fwhm = map(float, params)
    if not np.isfinite([a, b, c, fwhm]).all() or not (0 <= a <= 1 and min(b, c, fwhm) > 0):
        raise ValueError("Invalid ACF estimates.")
    run_afni(["3dClustSim", "-mask", mask_path, "-acf", *params[:3],
              "-ssave:masked", temp / "noise.nii", "-iter", "1000", "-seed", "20261102",
              "-both", "-pthr", "0.001", "-athr", "0.05", "-nodec",
              "-prefix", "ClustSim", "-cmd", "ClustSim.cmd"], out)
    table = out / "ClustSim.NN3_1sided.1D"
    p, k = np.loadtxt(table).reshape(2)
    niml = (out / "ClustSim.NN3_1sided.niml").read_text()
    attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', niml))
    if not (p == .001 and k >= 1 and float(attrs["athr"]) == .05 and
            int(attrs["iter"]) == 1000 and attrs["thresholding"] == "1-sided" and
            int(attrs["mask_count"]) == mask.sum() and len(list(temp.glob("noise_*.nii"))) == 1000):
        raise ValueError("Unexpected AFNI threshold table, mask or number of simulations.")
    return math.ceil(k)


def write_clusters(image, mask, df, extent, out):
    t = np.asarray(image.dataobj)
    if not np.isfinite(t[mask]).all() or not mask.any() or df <= 0 or extent < 1:
        raise ValueError("Invalid T map, mask, residual df or extent.")
    threshold = stats.t.isf(.001, df)
    records = []
    for sign, prefix in [(1, "P"), (-1, "N")]:
        labels, _ = ndimage.label(mask & (sign * t >= threshold), structure=np.ones((3, 3, 3)))
        sizes = np.bincount(labels.ravel())
        keep = [i for i in range(1, len(sizes)) if sizes[i] >= extent]
        keep.sort(key=lambda i: (-sizes[i], i))
        if sign == 1:
            union = np.isin(labels, keep).astype(np.uint8)
            nib.save(nib.Nifti1Image(union, image.affine), out / "positive_cluster_union.nii.gz")
        for rank, label in enumerate(keep, start=1):
            cluster = labels == label
            index = np.argmax(np.where(cluster, sign * t, -np.inf))
            point = np.unravel_index(index, t.shape)
            xyz = nib.affines.apply_affine(image.affine, point)
            seed = f"{prefix}{rank:03d}"
            filename = seed + ".nii.gz"
            nib.save(nib.Nifti1Image(cluster.astype(np.uint8), image.affine), out / filename)
            records.append([seed, filename, int(sizes[label]), float(t[point]), *xyz])
    with (out / "seeds.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["seed", "mask", "voxels", "peak_T", "x_mm", "y_mm", "z_mm"])
        w.writerows(records)
    return float(threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="One model directory from fit_cost_models.m")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    model, out = args.model.resolve(), args.output.resolve()
    spm = loadmat(model / "SPM.mat", simplify_cells=True)["SPM"]
    df = float(spm["xX"]["erdf"])
    mask_path = model / "mask.nii"
    mask_img = nib.load(mask_path)
    t_img = nib.load(model / "spmT_0002.nii")
    if mask_img.shape != t_img.shape or not np.allclose(mask_img.affine, t_img.affine):
        raise ValueError("Mask and T map grids differ.")
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        extent = infer_extent(model, mask_path, out, Path(tmp), spm["xX"]["X"].shape[0])
    threshold = write_clusters(t_img, np.asarray(mask_img.dataobj) > 0, df, extent, out)
    (out / "threshold.json").write_text(json.dumps({
        "residual_df": df, "voxel_p_one_sided": .001, "T_critical": threshold,
        "cluster_alpha_per_direction": .05, "NN": 3, "extent_voxels": extent,
        "n_simulations": 1000, "seed": 20261102
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
