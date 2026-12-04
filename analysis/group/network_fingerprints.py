"""Map cluster seeds to reference networks with the study's positive group-FC fingerprints."""

import argparse
import csv
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np


def read_manifest(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns {', '.join(fields)}.")
        rows = list(reader)
    if not rows or any(not row[f] for row in rows for f in fields):
        raise ValueError(f"Empty manifest or missing value in {path}.")
    return rows


def on_grid(path, reference, ndim):
    image = nib.load(path)
    if image.ndim != ndim or image.shape[:3] != reference.shape or not np.allclose(image.affine, reference.affine):
        raise ValueError(f"Input is not on the analysis grid: {path}")
    return image


def masks_from(rows, path, reference, domain, *, seeds=False):
    result = []
    for row in rows:
        image = on_grid(path.parent / row["mask"], reference, 3)
        data = np.asarray(image.dataobj)
        if not np.isfinite(data).all() or not np.isin(np.unique(data), [0, 1]).all():
            raise ValueError("Expected binary seed and reference-network masks.")
        if seeds and np.any(data[~domain]):
            raise ValueError("Seed extends beyond the analysis mask.")
        value = data[domain].astype(bool)
        if not value.any() or (not seeds and value.all()):
            raise ValueError("Mask has invalid support within the analysis domain.")
        result.append(value)
    return result


def normalized(data):
    data = np.asarray(data, dtype=np.float64)
    centered = data - data.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("BOLD input contains a constant or nonfinite series within the analysis mask.")
    return centered / norms


def group_design(rows):
    levels = sorted({r["dataset"] for r in rows})
    age_sex = np.array([[float(r["age"]), float(r["sex"])] for r in rows])
    if not np.isfinite(age_sex).all() or not np.isin(age_sex[:, 1], [0, 1]).all():
        raise ValueError("Invalid age or sex.")
    dummy = [[float(r["dataset"] == level) for level in levels[1:]] for r in rows]
    covariates = np.column_stack((age_sex, dummy))
    x = np.column_stack((np.ones(len(rows)), covariates - covariates.mean(axis=0)))
    if np.linalg.matrix_rank(x) != x.shape[1] or len(rows) <= x.shape[1]:
        raise ValueError("FC design is rank deficient or has no residual degrees of freedom.")
    return x


def intercept_t(cache, seed_index, design):
    pinv = np.linalg.pinv(design)
    variance_factor = pinv[0] @ pinv[0]
    df = len(design) - design.shape[1]
    result = np.empty(cache.shape[2], dtype=np.float64)
    for start in range(0, result.size, 4096):
        stop = min(result.size, start + 4096)
        y = np.tanh(cache[:, seed_index, start:stop].astype(np.float64))
        coef = pinv @ y
        resid = y - design @ coef
        se = np.sqrt((resid**2).sum(axis=0) * variance_factor / df)
        if np.any(se == 0):
            raise ValueError("Zero residual variance in the group FC model.")
        result[start:stop] = coef[0] / se
    return result


def network_metrics(positive, network):
    tp = np.count_nonzero(positive & network)
    tn = np.count_nonzero(~positive & ~network)
    sensitivity = tp / np.count_nonzero(network)
    specificity = tn / np.count_nonzero(~network)
    return sensitivity, specificity, .5 * (sensitivity + specificity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="Baseline TSV with bold, age, sex and dataset columns")
    parser.add_argument("mask", type=Path, help="Common whole-brain binary mask")
    parser.add_argument("seeds", type=Path, help="TSV with seed and mask; seed labels must be unique")
    parser.add_argument("networks", type=Path, help="TSV with network and binary mask")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    records = read_manifest(args.cohort, ["bold", "age", "sex", "dataset"])
    if len({(args.cohort.parent / r["bold"]).resolve() for r in records}) != len(records):
        raise ValueError("Duplicate BOLD path.")
    seed_rows = read_manifest(args.seeds, ["seed", "mask"])
    net_rows = read_manifest(args.networks, ["network", "mask"])
    seed_names = [r["seed"] for r in seed_rows]
    net_names = [r["network"] for r in net_rows]
    if len(set(seed_names)) != len(seed_names) or len(set(net_names)) != len(net_names):
        raise ValueError("Seed and network names must be unique within each manifest.")
    ref = nib.load(args.mask)
    domain = np.asarray(ref.dataobj) > 0
    if domain.ndim != 3 or not domain.any():
        raise ValueError("Expected a nonempty 3-D analysis mask.")
    seeds = masks_from(seed_rows, args.seeds, ref, domain, seeds=True)
    networks = masks_from(net_rows, args.networks, ref, domain)
    design = group_design(records)
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        cache = np.memmap(Path(tmp) / "FC.float32", mode="w+", dtype=np.float32,
                          shape=(len(records), len(seeds), int(domain.sum())))
        for i, row in enumerate(records):
            image = on_grid(args.cohort.parent / row["bold"], ref, 4)
            voxels = image.get_fdata(dtype=np.float32)[domain]
            means = np.stack([voxels[seed].mean(axis=0, dtype=np.float64) for seed in seeds])
            r = normalized(means) @ normalized(voxels).T
            cache[i] = np.arctanh(np.clip(r, -.9999999, .9999999)).astype(np.float32)
        coverage = np.empty((len(seeds), len(networks)))
        with (args.output / "per_seed.tsv").open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["seed", "t_map", "network", "network_voxels", "sensitivity", "specificity", "balanced_accuracy"])
            for i, name in enumerate(seed_names):
                t = intercept_t(cache, i, design)
                positive = t > 7
                whole = np.zeros(ref.shape, dtype=np.float32)
                whole[domain] = t
                filename = f"seed_{i + 1:03d}_FC_T.nii.gz"
                nib.save(nib.Nifti1Image(whole, ref.affine), args.output / filename)
                for j, network in enumerate(networks):
                    sensitivity, specificity, ba = network_metrics(positive, network)
                    coverage[i, j] = sensitivity
                    writer.writerow([name, filename, net_names[j], network.sum(), sensitivity, specificity, ba])
        del cache
    with (args.output / "network_coverage.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["network", "n_seeds", "mean_network_coverage_percent"])
        writer.writerows(zip(net_names, [len(seeds)] * len(networks), 100 * coverage.mean(axis=0)))


if __name__ == "__main__":
    main()
