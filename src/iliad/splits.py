"""Create and validate spatially buffered cross-validation assignments."""

from collections.abc import Sequence
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree


SUPPORTED_STRATEGIES = ("contiguous_x_block_bands", "buffered_2d_spatial_blocks")


def create_spatial_folds(
    spot_ids: Sequence[str],
    coordinates_um: np.ndarray,
    *,
    block_size_um: float,
    buffer_um: float,
    n_folds: int = 5,
    random_seed: int = 42,
    strategy: str = "contiguous_x_block_bands",
) -> list[dict]:
    """Partition spatial spots into buffered cross-validation folds.

    Supported strategies:
      - ``buffered_2d_spatial_blocks``: tiles the 2D plane into square blocks of
        side ``block_size_um`` and distributes blocks across folds in a spatially
        balanced pattern, ensuring every fold samples all tissue zones while
        enforcing a strict Euclidean buffer around validation spots.
      - ``contiguous_x_block_bands``: groups consecutive x-axis block columns
        into contiguous vertical validation bands (useful as a macro-extrapolation
        stress test).

    Validation covers each spot once. Folds contain source spot IDs, sorted for
    reproducibility. Distances use Euclidean distances between spot centers.
    """
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported split strategy {strategy!r}; expected one of {SUPPORTED_STRATEGIES}")
    ids = np.asarray(spot_ids)
    coordinates = np.asarray(coordinates_um, dtype=float)
    if ids.ndim != 1 or any(not isinstance(spot, str) or not spot for spot in ids):
        raise ValueError("spot_ids must be a one-dimensional sequence of nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("spot IDs must be unique within the training section")
    if len(ids) == 0:
        raise ValueError("at least one training spot is required")
    if coordinates.shape != (len(ids), 2) or not np.isfinite(coordinates).all():
        raise ValueError("coordinates must be finite x and y values for every spot")
    if len(np.unique(coordinates, axis=0)) != len(ids):
        raise ValueError("spot coordinates must be unique")
    if not np.isfinite(block_size_um) or block_size_um <= 0:
        raise ValueError("block_size_um must be positive and finite")
    if not np.isfinite(buffer_um) or buffer_um < 0:
        raise ValueError("buffer_um must be nonnegative and finite")
    if not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError("n_folds must be an integer greater than one")

    order = np.random.default_rng(random_seed).permutation(n_folds)
    folds = []

    if strategy == "contiguous_x_block_bands":
        x_blocks = np.floor((coordinates[:, 0] - coordinates[:, 0].min()) / block_size_um).astype(int)
        occupied_columns = np.unique(x_blocks)
        if len(occupied_columns) < n_folds:
            raise ValueError("There must be at least one occupied x-block column per fold")
        bands = np.array_split(occupied_columns, n_folds)
        for fold_index, band_index in enumerate(order):
            validation = np.isin(x_blocks, bands[band_index])
            distances = cKDTree(coordinates[validation]).query(coordinates, k=1)[0]
            excluded = ~validation & (distances <= buffer_um)
            training = ~validation & ~excluded
            if not training.any():
                raise ValueError(f"Fold {fold_index} has no training spots after buffering")
            folds.append({
                "fold": fold_index,
                "validation_x_block_columns": bands[band_index].tolist(),
                "train": sorted(ids[training].tolist()),
                "validation": sorted(ids[validation].tolist()),
                "buffer_excluded": sorted(ids[excluded].tolist()),
            })
    else:
        bx = np.floor((coordinates[:, 0] - coordinates[:, 0].min()) / block_size_um).astype(int)
        by = np.floor((coordinates[:, 1] - coordinates[:, 1].min()) / block_size_um).astype(int)
        occupied_blocks = sorted({(int(x), int(y)) for x, y in zip(bx, by, strict=True)})
        if len(occupied_blocks) < n_folds:
            raise ValueError("There must be at least one occupied 2D spatial block per fold")
        # Assign blocks with a 2D modular pattern (bx + 2*by) % n_folds for even
        # spatial spread across the tissue; fall back to round-robin if any fold
        # is empty on sparse/irregular grids.
        block_to_group = {block: (block[0] + 2 * block[1]) % n_folds for block in occupied_blocks}
        if len(set(block_to_group.values())) < n_folds:
            block_to_group = {block: idx % n_folds for idx, block in enumerate(occupied_blocks)}
        spot_groups = np.array(
            [block_to_group[(int(x), int(y))] for x, y in zip(bx, by, strict=True)], dtype=int
        )
        for fold_index, group_index in enumerate(order):
            validation = spot_groups == group_index
            distances = cKDTree(coordinates[validation]).query(coordinates, k=1)[0]
            excluded = ~validation & (distances <= buffer_um)
            training = ~validation & ~excluded
            if not training.any():
                raise ValueError(f"Fold {fold_index} has no training spots after buffering")
            val_blocks = sorted(
                [list(b) for b, g in block_to_group.items() if g == group_index]
            )
            folds.append({
                "fold": fold_index,
                "validation_blocks": val_blocks,
                "train": sorted(ids[training].tolist()),
                "validation": sorted(ids[validation].tolist()),
                "buffer_excluded": sorted(ids[excluded].tolist()),
            })

    validate_spatial_folds(folds, ids, coordinates, buffer_um=buffer_um)
    return folds


def validate_spatial_folds(
    folds: list[dict], spot_ids: Sequence[str], coordinates_um: np.ndarray, *, buffer_um: float
) -> None:
    """Reject missing, repeated, overlapping, or spatially unbuffered assignments."""
    ids = list(spot_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("spot IDs must be unique")
    coordinates = np.asarray(coordinates_um, dtype=float)
    if coordinates.shape != (len(ids), 2) or not np.isfinite(coordinates).all():
        raise ValueError("coordinates must be finite x and y values for every spot")
    if not np.isfinite(buffer_um) or buffer_um < 0:
        raise ValueError("buffer_um must be nonnegative and finite")
    expected = set(ids)
    lookup = {spot: coordinates[index] for index, spot in enumerate(ids)}
    seen_validation = set()
    if len({fold["fold"] for fold in folds}) != len(folds) or len(folds) < 2:
        raise ValueError("fold numbers must be unique and at least two folds are required")
    for fold in folds:
        groups = {}
        for name in ("train", "validation", "buffer_excluded"):
            values = fold[name]
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate IDs in fold {fold['fold']} {name}")
            groups[name] = set(values)
        train, validation, excluded = (groups[key] for key in ("train", "validation", "buffer_excluded"))
        if not train or not validation or train | validation | excluded != expected:
            raise ValueError(f"Fold {fold['fold']} does not partition all training spots")
        if train & validation or train & excluded or validation & excluded:
            raise ValueError(f"Fold {fold['fold']} contains overlapping assignments")
        if seen_validation & validation:
            raise ValueError("A spot appears in more than one validation fold")
        seen_validation.update(validation)
        train_coords = np.array([lookup[spot] for spot in sorted(train)])
        validation_coords = np.array([lookup[spot] for spot in sorted(validation)])
        distances = cKDTree(validation_coords).query(train_coords, k=1)[0]
        if np.any(distances <= buffer_um):
            raise ValueError(f"Fold {fold['fold']} has training spots within the buffer")
        if excluded:
            excluded_coords = np.array([lookup[spot] for spot in sorted(excluded)])
            distances = cKDTree(validation_coords).query(excluded_coords, k=1)[0]
            if np.any(distances > buffer_um):
                raise ValueError(f"Fold {fold['fold']} excludes spots outside the buffer")
    if seen_validation != expected:
        raise ValueError("Validation folds do not cover every training spot exactly once")


def spot_fingerprint(spot_records: list[dict]) -> str:
    """Hash stable spot IDs and coordinates independently of input order."""
    ordered = sorted(
        ([record["spot_id"], record["x_um"], record["y_um"]] for record in spot_records),
        key=lambda row: row[0],
    )
    payload = json.dumps(ordered, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
