"""Load independent cell-type expression profiles for RNA deconvolution."""

import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse


def load_reference(root: Path, config: dict) -> pd.DataFrame:
    """Return genes by cell types, with non-log relative expression values."""
    path = Path(config["path"]).expanduser()
    if not path.is_absolute():
        path = root / path
    if config["format"] == "rds":
        import pyreadr

        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                member = config["rds_member"]
                if member not in archive.namelist():
                    raise ValueError(f"{member!r} is absent from {path}")
                with archive.open(member) as stream:
                    obj = pyreadr.read_r(io.BytesIO(stream.read()))
        else:
            obj = pyreadr.read_r(path)
        if len(obj) != 1 or not isinstance(next(iter(obj.values())), pd.DataFrame):
            raise ValueError("The selected RDS must contain one gene-by-cell-type matrix")
        return next(iter(obj.values()))

    if config["format"] != "h5ad":
        raise ValueError(f"Unsupported reference format: {config['format']}")
    try:
        import anndata
    except ImportError as error:
        raise ValueError("Install the h5ad optional dependencies to load this reference") from error

    adata = anndata.read_h5ad(path)
    options = config["h5ad"]
    layer = options.get("counts_layer")
    matrix = adata.X if layer is None else adata.layers[layer]
    gene_column = options.get("gene_symbol_column")
    if gene_column is None:
        raw_genes = pd.Index(adata.var_names)
    else:
        if gene_column not in adata.var:
            raise ValueError(f"Missing h5ad gene symbol column: {gene_column}")
        raw_genes = pd.Index(adata.var[gene_column])
    if raw_genes.isna().any():
        raise ValueError("Reference gene symbols must not contain missing values")
    genes = pd.Index(raw_genes.astype(str))
    if (genes.str.strip() == "").any():
        raise ValueError("Reference gene symbols must be nonempty strings")
    if options["representation"] == "profiles":
        values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        return pd.DataFrame(values.T, index=genes, columns=adata.obs_names)
    if options["representation"] != "single_cell":
        raise ValueError("h5ad representation must be profiles or single_cell")

    cell_column = options["cell_type_column"]
    if cell_column not in adata.obs:
        raise ValueError(f"Missing h5ad cell type column: {cell_column}")
    labels = adata.obs[cell_column]
    if labels.isna().any() or (labels.astype(str).str.strip() == "").any():
        raise ValueError("Every reference cell needs a cell-type label")
    if sparse.issparse(matrix):
        counts = matrix.tocsr().astype(float)
        if not np.isfinite(counts.data).all() or (counts.data < 0).any():
            raise ValueError("Reference counts must be finite and nonnegative")
    else:
        counts = np.asarray(matrix, dtype=float)
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Reference counts must be finite and nonnegative")
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if (totals <= 0).any():
        raise ValueError("Each reference cell must have a positive count total")

    label_values = labels.astype(str).to_numpy()
    cell_types = sorted(set(label_values))
    normalized = sparse.diags(1 / totals) @ counts if sparse.issparse(counts) else counts / totals[:, None]
    profiles = []
    for cell_type in cell_types:
        mean = normalized[label_values == cell_type].mean(axis=0)
        profiles.append(np.asarray(mean).ravel())
    return pd.DataFrame(np.column_stack(profiles), index=genes, columns=cell_types)
