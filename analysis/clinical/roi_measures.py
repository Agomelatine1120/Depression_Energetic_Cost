"""Extract SCAN-related mean cost and target-to-ROI FC from one session."""
import argparse
import json

import nibabel as nib
import numpy as np

TARGET = np.array([-37., 28., 48.])
COST_AFFINE = np.array([[2, 0, 0, -96.5], [0, 2, 0, -132.5], [0, 0, 2, -78.5], [0, 0, 0, 1]])
BOLD_AFFINE = np.array([[-2, 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]])


def indices_on_bold(indices, region, bold):
    if bold.shape[:3] == region.shape and np.allclose(bold.affine, region.affine):
        return indices
    if (region.shape == (97, 115, 97) and bold.shape[:3] == (91, 109, 91)
            and np.array_equal(region.affine, COST_AFFINE) and np.array_equal(bold.affine, BOLD_AFFINE)):
        mapped = np.column_stack([93-indices[:, 0], indices[:, 1]-3, indices[:, 2]-3])
        if np.all((mapped >= 0) & (mapped < bold.shape[:3])):
            return mapped
    raise ValueError("Supply aligned inputs or the supported registered cost and BOLD grids.")


def extract(cost, region, bold=None):
    if len(region.shape) != 3 or cost.shape != region.shape or not np.allclose(cost.affine, region.affine):
        raise ValueError("Cost and region must share a 3D grid.")
    mask = np.asarray(region.dataobj) > 0
    values = np.asarray(cost.dataobj)[mask]
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Empty ROI or non-finite cost values.")
    result = dict(cost_mean=float(np.mean(values, dtype=np.float64)), roi_voxels=int(mask.sum()))
    if bold is None:
        return result
    if len(bold.shape) != 4 or bold.shape[3] < 3:
        raise ValueError("A denoised 4D BOLD time series is required.")
    xyz = np.indices(region.shape).reshape(3, -1).T
    world = nib.affines.apply_affine(region.affine, xyz)
    target = xyz[np.linalg.norm(world - TARGET, axis=1) <= 5.0]
    if not target.size:
        raise ValueError("The target sphere does not intersect the input grid.")
    data = np.asarray(bold.dataobj, dtype=np.float32)
    signals = []
    for indices in [target, np.argwhere(mask)]:
        indices = indices_on_bold(indices, region, bold)
        signals.append(data[tuple(indices.T)].mean(axis=0, dtype=np.float64))
    if not np.isfinite(signals).all() or np.any(np.std(signals, axis=1) == 0):
        raise ValueError("Non-finite or constant target or ROI time series.")
    r = float(np.corrcoef(signals)[0, 1])
    if abs(r) >= 1:
        raise ValueError("A perfect correlation has no finite Fisher z.")
    result.update(target_fc_r=r, target_fc_z=float(np.arctanh(r)),
                  target_voxels=len(target), frames=bold.shape[3])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cost", help="Individual cost NIfTI")
    p.add_argument("roi", help="Binary union of positive clusters on the cost grid")
    p.add_argument("--bold", help="Denoised time series in MNI space for target-to-ROI FC")
    a = p.parse_args()
    print(json.dumps(extract(nib.load(a.cost), nib.load(a.roi), nib.load(a.bold) if a.bold else None)))
