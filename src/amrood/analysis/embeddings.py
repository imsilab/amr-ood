"""Embedding extraction and dimensionality reduction (scaffolded)."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def extract_embeddings(model, dataset, device: str = "cpu") -> np.ndarray:
    """Extract pre-head embeddings via a forward hook on ``prediction_head``."""
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    model.to(device)

    hook_out: list = []

    def _hook(module, inp, out):
        hook_out.append(inp[0].detach().cpu().numpy())

    if not hasattr(model, "prediction_head"):
        logger.warning("Model has no 'prediction_head' – cannot extract embeddings")
        return np.array([])

    handle = model.prediction_head.register_forward_hook(_hook)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            model(batch["bacteria"].to(device), batch["drug"].to(device))

    handle.remove()
    return np.concatenate(hook_out) if hook_out else np.array([])


def reduce_dimensions(embeddings: np.ndarray, method: str = "pca", n_components: int = 2) -> np.ndarray:
    """PCA or t-SNE reduction for visualisation."""
    if embeddings.size == 0:
        return embeddings
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=n_components).fit_transform(embeddings)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=n_components, random_state=42).fit_transform(embeddings)
    raise ValueError(f"Unknown method: {method}")
