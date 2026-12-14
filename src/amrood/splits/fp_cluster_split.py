"""Fingerprint-cluster-cold split (UMAP scaffold).

Clusters drugs by Morgan fingerprint similarity, then holds out entire
clusters for val/test.  This replaces exact Bemis-Murcko scaffold matching
with a continuous, data-driven grouping that captures structural similarity
more broadly.

Algorithm
---------
1. Compute Morgan fingerprints for all drugs.
2. (Optional) Reduce dimensionality with UMAP.
3. Cluster with Agglomerative Clustering (Ward linkage, distance threshold).
4. Assign clusters to train/val/test using greedy deficit-first allocation.
5. Every val/test drug has structurally similar drugs in train (by cluster
   proximity), providing the local-edit OOD signal.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _cluster_drugs(
    fp_matrix: np.ndarray,
    drug_ids: List[str],
    n_clusters: Optional[int] = None,
    distance_threshold: Optional[float] = None,
    use_umap: bool = True,
    umap_n_components: int = 10,
    umap_n_neighbors: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Cluster drugs by fingerprint, return (labels, embedding).

    Uses Agglomerative Clustering on (optionally UMAP-reduced) fingerprints.
    If neither n_clusters nor distance_threshold is given, defaults to
    n_clusters = max(5, n_drugs // 5) to create reasonably sized clusters.
    """
    from sklearn.cluster import AgglomerativeClustering

    n_drugs = len(drug_ids)
    embedding = None

    if use_umap and n_drugs > umap_n_components + 2:
        try:
            import umap
            reducer = umap.UMAP(
                n_components=min(umap_n_components, n_drugs - 2),
                n_neighbors=min(umap_n_neighbors, n_drugs - 1),
                metric="jaccard",
                random_state=seed,
            )
            embedding = reducer.fit_transform(fp_matrix)
            data_for_clustering = embedding
            logger.info(
                "UMAP reduction: %d dims → %d dims",
                fp_matrix.shape[1], embedding.shape[1],
            )
        except ImportError:
            logger.warning("umap-learn not installed; clustering on raw fingerprints")
            data_for_clustering = fp_matrix
    else:
        data_for_clustering = fp_matrix

    if n_clusters is None and distance_threshold is None:
        n_clusters = max(5, n_drugs // 5)

    if n_clusters is not None:
        n_clusters = min(n_clusters, n_drugs)

    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        distance_threshold=distance_threshold if n_clusters is None else None,
        metric="euclidean",
        linkage="ward",
    )
    labels = clusterer.fit_predict(data_for_clustering)
    n_actual = len(set(labels))
    logger.info("Clustered %d drugs into %d clusters", n_drugs, n_actual)

    # Log cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    for cl, cnt in sorted(zip(unique, counts), key=lambda x: -x[1]):
        members = [drug_ids[i] for i in range(n_drugs) if labels[i] == cl]
        logger.info("  Cluster %d: %d drugs %s", cl, cnt,
                     members if cnt <= 8 else members[:5] + ["..."])

    return labels, embedding


def fp_cluster_cold_split(
    df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    fp_matrix: Optional[np.ndarray] = None,
    fp_drug_ids: Optional[List[str]] = None,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    n_clusters: Optional[int] = None,
    use_umap: bool = True,
) -> Dict[str, Any]:
    """Split with disjoint fingerprint clusters across partitions.

    Parameters
    ----------
    df : DataFrame
        Pairs table with ``drug_id`` column.
    drugs_df : DataFrame
        Drugs table with ``drug_id`` and ``smiles``/``smiles_std``.
    fp_matrix, fp_drug_ids : optional
        Pre-computed fingerprint matrix and corresponding drug IDs.
        If None, computed from drugs_df.
    n_clusters : int, optional
        Number of clusters. Default: max(5, n_drugs // 5).
    use_umap : bool
        Whether to use UMAP dimensionality reduction before clustering.

    Returns
    -------
    Dict with keys 'train', 'val', 'test' (np arrays of indices),
    and '_metadata' with cluster info.
    """
    # Compute fingerprints if not provided
    if fp_matrix is None or fp_drug_ids is None:
        from amrood.chemistry.fingerprints import compute_fingerprint_matrix
        fp_drug_ids, fp_matrix = compute_fingerprint_matrix(drugs_df)

    all_drugs = set(df["drug_id"].astype(str).unique())
    fp_set = set(str(d) for d in fp_drug_ids)

    # Drugs without fingerprints go to train
    no_fp_drugs = all_drugs - fp_set
    if no_fp_drugs:
        logger.info("Drugs without fingerprints → train: %s", no_fp_drugs)

    # Cluster
    labels, embedding = _cluster_drugs(
        fp_matrix, [str(d) for d in fp_drug_ids],
        n_clusters=n_clusters, use_umap=use_umap, seed=seed,
    )

    drug_to_cluster = {}
    for i, did in enumerate(fp_drug_ids):
        drug_to_cluster[str(did)] = int(labels[i])

    # Count pairs per cluster
    df_copy = df.copy()
    df_copy["_cluster"] = df_copy["drug_id"].astype(str).map(drug_to_cluster)

    no_cluster_mask = df_copy["_cluster"].isna()
    no_cluster_idx = np.where(no_cluster_mask)[0]

    with_cluster = df_copy[~no_cluster_mask]
    cluster_counts = with_cluster["_cluster"].value_counts()
    sorted_clusters = cluster_counts.index.tolist()

    rng = np.random.RandomState(seed)
    rng.shuffle(sorted_clusters)
    sorted_clusters.sort(key=lambda c: -cluster_counts[c])

    n_total = len(with_cluster)
    target = {
        "train": int(n_total * train_frac),
        "val": int(n_total * val_frac),
        "test": n_total - int(n_total * train_frac) - int(n_total * val_frac),
    }
    current = {"train": 0, "val": 0, "test": 0}
    assignment: Dict[int, str] = {}

    for cluster_id in sorted_clusters:
        deficit = {k: target[k] - current[k] for k in target}
        best = max(deficit, key=deficit.get)
        assignment[cluster_id] = best
        current[best] += int(cluster_counts[cluster_id])

    # Build index arrays
    train_idx = list(no_cluster_idx)
    val_idx: List[int] = []
    test_idx: List[int] = []

    for idx, row in with_cluster.iterrows():
        part = assignment.get(int(row["_cluster"]), "train")
        if part == "train":
            train_idx.append(idx)
        elif part == "val":
            val_idx.append(idx)
        else:
            test_idx.append(idx)

    split = {
        "train": np.array(train_idx, dtype=int),
        "val": np.array(val_idx, dtype=int),
        "test": np.array(test_idx, dtype=int),
    }

    # Metadata
    cluster_assignment_detail = {}
    for cl_id, part in assignment.items():
        members = [str(fp_drug_ids[i]) for i in range(len(fp_drug_ids))
                    if int(labels[i]) == cl_id]
        cluster_assignment_detail[str(cl_id)] = {
            "split": part, "n_drugs": len(members), "drugs": members,
        }

    metadata = {
        "n_clusters": len(set(labels)),
        "use_umap": use_umap,
        "cluster_assignments": cluster_assignment_detail,
        "n_no_fp_drugs": len(no_fp_drugs),
    }

    logger.info(
        "fp_cluster_cold_split: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%), clusters=%d",
        len(split["train"]), 100 * len(split["train"]) / len(df),
        len(split["val"]), 100 * len(split["val"]) / len(df),
        len(split["test"]), 100 * len(split["test"]) / len(df),
        len(set(labels)),
    )

    # Log cluster→split mapping
    for part_name in ("train", "val", "test"):
        clusters_in_part = [c for c, p in assignment.items() if p == part_name]
        drugs_in_part = []
        for c in clusters_in_part:
            drugs_in_part.extend(
                cluster_assignment_detail[str(c)]["drugs"]
            )
        logger.info("  %s: %d clusters, %d drugs",
                     part_name, len(clusters_in_part), len(drugs_in_part))

    split["_metadata"] = metadata
    return split
