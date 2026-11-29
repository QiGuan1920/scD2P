"""Reference projection utilities for scD2P."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import non_negative_factorization

from .model import scD2PModel, _align_to_reference_genes
from .utils import make_batches


def project_adata(
    adata: Any,
    model: scD2PModel,
    layer: str | None = "lognorm",
    batch_size: int = 10000,
) -> dict[str, np.ndarray]:
    """Project a new AnnData object into a fitted scD2P reference space.

    The query genes are aligned to the reference gene order. Basal and
    perturbation scores are then calculated and stored in ``adata.obsm``.

    Parameters
    ----------
    adata:
        Query AnnData object to project.
    model:
        Fitted scD2P reference model.
    layer:
        Expression layer to use. If ``None``, use ``adata.X``.
    batch_size:
        Number of cells processed per batch during basal projection.

    Returns
    -------
    dict[str, numpy.ndarray]
        Dictionary containing ``z_basal``, ``z_pert``, and ``z``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    x_aligned = _align_to_reference_genes(adata, model, layer)
    n_cells = x_aligned.shape[0]

    z_basal = np.zeros((n_cells, model.n_basal), dtype=np.float32)
    h64 = model.h_basal_filtered.astype(np.float64, copy=False)

    for start, end in make_batches(n_cells, batch_size):
        x_batch = np.maximum(x_aligned[start:end, model.gene_mask], 0).astype(np.float64)
        w_batch, _, _ = non_negative_factorization(
            x_batch,
            W=None,
            H=h64,
            n_components=model.n_basal,
            init="custom",
            update_H=False,
            max_iter=100,
        )
        z_basal[start:end] = w_batch.astype(np.float32, copy=False)

    basal_pred = z_basal @ model.ridge_coef.T + model.ridge_intercept
    residual = x_aligned - basal_pred
    z_pert = (residual - model.ipca_mean) @ model.ipca_components.T
    z_pert = z_pert.astype(np.float32, copy=False)

    adata.obsm["X_zb"] = z_basal
    adata.obsm["X_zp"] = z_pert
    adata.obsm["X_z"] = np.hstack([z_basal, z_pert])

    return {"z_basal": z_basal, "z_pert": z_pert, "z": adata.obsm["X_z"]}
