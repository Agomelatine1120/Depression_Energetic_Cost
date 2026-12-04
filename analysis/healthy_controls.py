"""Healthy-cohort map agreement, cortical coupling and sign consistency (Figure 1)."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from energetic_cost import fit_cost, smooth_in_mask
from prepare_maps import aligned, mask_data


def parcel_groups(labels):
    """Return voxel indices for each parcel in label order, ignoring background."""
    if not np.array_equal(np.unique(labels[labels > 0]), np.arange(1, 401)):
        raise ValueError("All 400 Schaefer parcels must be represented.")
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    edges = np.searchsorted(sorted_labels, np.arange(1, 402))
    return [order[a:b] for a, b in zip(edges[:-1], edges[1:])]


def correlation(x, y):
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("A comparison map is nonfinite or constant.")
    return float(np.corrcoef(x, y)[0, 1])


def aligned_values(path, grid, mask):
    values = np.asarray(aligned(path, grid).dataobj, dtype=np.float32)
    if not np.isfinite(values[mask]).all():
        raise ValueError(f"Nonfinite values within analysis mask: {path}")
    return values


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    grid = nib.load(args.mask)
    mask = mask_data(grid)
    context = mask & mask_data(aligned(args.context, grid))
    atlas = np.asarray(aligned(args.atlas, grid).dataobj)
    support = mask & (atlas > 0)
    parcels = parcel_groups(atlas[support])
    context_parcels = parcel_groups(np.asarray(aligned(args.context_atlas, grid).dataobj)[context])
    sigma = 4 / (np.sqrt(8 * np.log(2)) * nib.affines.voxel_sizes(grid.affine))
    smooth_mask = gaussian_filter(mask.astype(np.float32), sigma, mode="constant", cval=0)

    with args.records.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if {r["cohort"] for r in rows} != {"HC1", "HC2"}:
        raise ValueError("The manifest must include only HC1 and HC2 and contain both cohorts.")
    canonical = {"HC1": [], "HC2": []}
    cortical_x, cortical_y, cortical_cost, canonical_medians = [], [], [], []
    for row in rows:
        def load(field):
            return aligned_values(args.records.parent / row[field], grid, mask)

        degree, pet = load("degree"), load("wbsuvr")
        if args.inputs_smoothed:
            x, y = degree[context].astype(float), pet[context].astype(float)
        else:
            x = smooth_in_mask(degree, mask, sigma, smooth_mask)[context[mask]]
            y = smooth_in_mask(pet, mask, sigma, smooth_mask)[context[mask]]
        residual, _ = fit_cost(y, x)
        cortical_x.append(((x - x.mean()) / x.std()).astype(np.float32))
        cortical_y.append(y.astype(np.float32))
        cortical_cost.append([np.median(residual[idx]) for idx in context_parcels])
        costs = load("cost")[support]
        canonical[row["cohort"]].append(costs)
        values = costs.astype(float)
        canonical_medians.append([np.median(values[idx]) for idx in parcels])

    means = {}
    for cohort, cost_vectors in canonical.items():
        median_map = np.median(np.stack(cost_vectors), axis=0).astype(np.float64)
        means[cohort] = np.array([median_map[idx].mean() for idx in parcels])
    cortical_cost = np.asarray(cortical_cost)
    positive = (cortical_cost > 0).sum(axis=0)
    negative = (cortical_cost < 0).sum(axis=0)
    sign = np.where(positive > .95 * len(rows), 1, np.where(negative > .95 * len(rows), -1, 0))
    expansion_target = np.median(canonical_medians, axis=0)
    report = {
        "cohort_n": {k: len(v) for k, v in canonical.items()},
        "canonical_voxels": int(mask.sum()), "parcel_support_voxels": int(support.sum()),
        "context_voxels": int(context.sum()),
        "hc1_vs_hc2_pearson_r": correlation(means["HC1"], means["HC2"]),
        "group_cortical_wbsuvr_vs_degree_r": correlation(np.median(cortical_x, axis=0).astype(float),
                                                         np.median(cortical_y, axis=0).astype(float)),
    }
    if args.expansion:
        expansion = np.load(args.expansion, allow_pickle=False)
        if expansion.shape != (400,) or not np.isfinite(expansion).all():
            raise ValueError("Expected a finite 400-parcel expansion map in Schaefer order.")
        report["hc_vs_expansion_pearson_r"] = correlation(expansion, expansion_target)

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "coupling.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.output / "parcels.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["parcel_id", "hc1", "hc2", "expansion_target", "contextual_median_cost",
                         "n_positive", "n_negative", "consistent_sign"])
        writer.writerows(zip(range(1, 401), means["HC1"], means["HC2"], expansion_target,
                             np.median(cortical_cost, axis=0), positive, negative, sign))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="TSV with cohort, cost, degree and wbsuvr paths")
    parser.add_argument("mask", help="Full common analysis mask")
    parser.add_argument("atlas", help="Canonical cortical extraction atlas with Schaefer labels 1–400")
    parser.add_argument("context", help="Cortical support for the separate descriptive voxelwise fit")
    parser.add_argument("context_atlas", help="Surface-matched Schaefer labels for contextual parcel medians")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--inputs-smoothed", action="store_true", help="Use degree and wbSUVR already smoothed at 4 mm")
    parser.add_argument("--expansion", help="Optional Wei cortical expansion reference as a 400-element .npy")
    run(parser.parse_args())
