"""Transfer bounded UIFO parameters and select independent library candidates."""

from collections import defaultdict

import numpy as np

MAX_LOSS = 0.25
PER_LAYOUT = 4
MIN_LOSS_GAP = 0.01
MIN_RMS = 0.05


def parameter_keys(problem):
    keys = [f"{pair[0]!r}|{pair[1]!r}" for pair in problem.optimization_pairs]
    if len(set(keys)) != problem.n_params or len(keys) != problem.n_params:
        raise ValueError("Expected one unique library key per parameter")
    return keys


def rotations(topology):
    """Four equivalent orientations of a 3×3 interior with 12 boundary ports."""
    cells, ports = topology.split("-")
    grid = np.empty((5, 5), dtype="U1")
    boundary = np.zeros_like(grid, dtype=bool)
    boundary[[0, -1], 1:-1] = boundary[1:-1, [0, -1]] = True
    grid[1:-1, 1:-1] = np.array(list(cells)).reshape(3, 3)
    grid[boundary] = list(ports)
    turn = str.maketrans("ABCDEFGH", "CDBAGHFE")
    orbit = set()
    for _ in range(4):
        interior = "".join(grid[1:-1, 1:-1].flat)
        orbit.add(interior + "-" + "".join(grid[boundary]))
        grid = np.rot90(grid, -1)
        grid[1:-1, 1:-1] = np.array(list("".join(grid[1:-1, 1:-1].flat).translate(turn))).reshape(3, 3)
    return orbit


def transfer(kv, keys):
    """Use exact shared coordinates and each donor's property median for new sites."""
    properties = defaultdict(list)
    for k, value in kv.items():
        properties[k.split("|", 1)[1]].append(value)
    needed = {key.split("|", 1)[1] for key in keys if key not in kv}
    missing = needed - properties.keys()
    if missing:
        raise ValueError(f"Donor lacks properties {sorted(missing)}")
    medians = {token: np.median(properties[token]) for token in needed}
    return [kv[key] if key in kv else medians[key.split("|", 1)[1]] for key in keys]


def candidates(problem, entries):
    keys = parameter_keys(problem)
    excluded = rotations(problem._topology_string)
    indices = [i for i, row in enumerate(entries) if row["topology"] not in excluded]
    if not indices:
        raise ValueError("No donors outside the target's rotation orbit")
    x = np.asarray([transfer(entries[i]["kv"], keys) for i in indices], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite donor parameters")
    lo, hi = np.asarray(problem.bounds)
    unit = np.clip((x - lo) / (hi - lo), 1e-12, 1 - 1e-12)
    return np.asarray(indices), np.log(unit / (1 - unit))


def select(losses, x, bounds):
    """One best feasible state per start enters this loss-ordered filter."""
    lo, hi = bounds
    u = (x - lo) / (hi - lo)
    keep = []
    for i in np.argsort(losses, kind="stable"):
        if losses[i] > MAX_LOSS or len(keep) == PER_LAYOUT:
            break
        if all(abs(losses[i] - losses[j]) >= MIN_LOSS_GAP and np.mean((u[i] - u[j]) ** 2) >= MIN_RMS**2 for j in keep):
            keep.append(int(i))
    return keep
