"""Edit-chain cold split: test drugs at k-hop MMP distance from train.

Tests extrapolation along MMP (matched molecular pair) graph paths.
A drug at hop k=1 is a direct MMP neighbour of a train drug (same as
local_edit_cold).  A drug at k=2 is connected via one intermediate drug,
testing whether the model can propagate structure–activity reasoning
along an edit chain.

This split is particularly relevant for lead optimisation scenarios
where chemists explore chains of structural modifications.
"""

import logging
from collections import defaultdict, deque
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _bfs_distances(
    adj: Dict[str, Set[str]],
    sources: Set[str],
) -> Dict[str, int]:
    """BFS from *sources* returning shortest hop distance to every reachable node."""
    dist: Dict[str, int] = {s: 0 for s in sources}
    queue = deque(sources)
    while queue:
        node = queue.popleft()
        for nb in adj.get(node, set()):
            if nb not in dist:
                dist[nb] = dist[node] + 1
                queue.append(nb)
    return dist


def edit_chain_cold_split(
    df: pd.DataFrame,
    edit_pairs: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    target_hop: int = 2,
    min_test_drugs: int = 2,
) -> Dict[str, np.ndarray]:
    """Split so that test drugs are exactly *target_hop* MMP hops from train.

    Algorithm
    ---------
    1. Build undirected MMP adjacency graph.
    2. Assign ~train_frac of drugs to train (high-connectivity first),
       ensuring the MMP graph is well-anchored.
    3. BFS from train set to compute hop distance for every drug.
    4. Drugs at ``hop == target_hop`` → test candidates.
    5. Drugs at ``hop == 1`` → val candidates (easier OOD for validation).
    6. Unreachable or hop-0 drugs → train.
    7. If too few test drugs at target_hop, fall back to target_hop−1.

    Parameters
    ----------
    target_hop : int
        Desired MMP-graph hop distance for test drugs (default 2).
    """
    rng = np.random.RandomState(seed)

    if edit_pairs.empty:
        logger.warning("No edit pairs — falling back to cold_drug_split")
        from .cold_drug_split import cold_drug_split
        return cold_drug_split(df, seed, train_frac, val_frac)

    # 1. Build adjacency graph
    adj: Dict[str, Set[str]] = defaultdict(set)
    for _, row in edit_pairs.iterrows():
        a, b = str(row["drug_id_a"]), str(row["drug_id_b"])
        adj[a].add(b)
        adj[b].add(a)

    all_drugs = set(df["drug_id"].astype(str).unique())
    edit_drugs = set(adj.keys())
    non_edit_drugs = all_drugs - edit_drugs
    drug_pair_count = df["drug_id"].astype(str).value_counts().to_dict()

    # 2. Select train drugs
    # Non-edit drugs always go to train (no MMP context)
    train_drugs: Set[str] = set(non_edit_drugs)

    # Among edit drugs, select high-connectivity ones for train
    edit_drug_list = sorted(edit_drugs)
    rng.shuffle(edit_drug_list)
    edit_drug_list.sort(key=lambda d: -drug_pair_count.get(d, 0))
    n_train_edit = max(2, int(len(edit_drug_list) * train_frac))
    train_drugs.update(edit_drug_list[:n_train_edit])

    # 3. BFS from train drugs
    hop_dist = _bfs_distances(adj, train_drugs & edit_drugs)

    # Classify remaining drugs by hop distance
    remaining = [d for d in edit_drug_list if d not in train_drugs]
    drugs_by_hop: Dict[int, list] = defaultdict(list)
    unreachable = []
    for d in remaining:
        h = hop_dist.get(d)
        if h is None:
            unreachable.append(d)
        elif h > 0:
            drugs_by_hop[h].append(d)
        else:
            # hop == 0 means it's in train (shouldn't happen for remaining)
            pass

    # Unreachable drugs → train
    train_drugs.update(unreachable)

    available_hops = sorted(drugs_by_hop.keys())
    logger.info(
        "edit_chain_cold: edit_drugs=%d, train=%d, hop_distribution=%s, unreachable=%d",
        len(edit_drugs), len(train_drugs),
        {h: len(ds) for h, ds in sorted(drugs_by_hop.items())},
        len(unreachable),
    )

    # 4. Select test drugs at target_hop (fall back if too few)
    test_drugs: Set[str] = set()
    actual_hop = target_hop

    for hop in range(target_hop, 0, -1):
        candidates = drugs_by_hop.get(hop, [])
        if len(candidates) >= min_test_drugs:
            test_drugs = set(candidates)
            actual_hop = hop
            break
        logger.info("  hop=%d has only %d drugs (need %d), trying hop=%d",
                     hop, len(candidates), min_test_drugs, hop - 1)

    if not test_drugs:
        # Last resort: use hop=1 drugs
        if drugs_by_hop.get(1):
            test_drugs = set(drugs_by_hop[1])
            actual_hop = 1
        else:
            logger.warning("No MMP-reachable drugs for test — falling back to cold_drug")
            from .cold_drug_split import cold_drug_split
            return cold_drug_split(df, seed, train_frac, val_frac)

    if actual_hop != target_hop:
        logger.warning(
            "Target hop=%d not achievable, using hop=%d (%d drugs)",
            target_hop, actual_hop, len(test_drugs),
        )

    # 5. Val drugs: prefer hop=1 (easier OOD for validation signal)
    val_drugs: Set[str] = set()
    for hop in sorted(drugs_by_hop.keys()):
        for d in drugs_by_hop[hop]:
            if d not in test_drugs and d not in train_drugs:
                val_drugs.add(d)

    # If val is empty, split test
    if not val_drugs and len(test_drugs) > 2:
        test_list = sorted(test_drugs)
        rng.shuffle(test_list)
        n_move = max(1, len(test_list) // 3)
        val_drugs = set(test_list[:n_move])
        test_drugs -= val_drugs

    # Remaining drugs → train
    assigned = train_drugs | val_drugs | test_drugs
    for d in all_drugs - assigned:
        train_drugs.add(d)

    # Log
    for name, drug_set in [("test", test_drugs), ("val", val_drugs)]:
        for d in sorted(drug_set):
            h = hop_dist.get(d, -1)
            nbs = adj.get(d, set())
            train_nbs = nbs & train_drugs
            logger.info("  %s drug %s: hop=%d, %d train MMP-neighbors",
                        name, d, h, len(train_nbs))

    # 6. Project to pair indices
    drug_split = {}
    for d in train_drugs:
        drug_split[d] = "train"
    for d in val_drugs:
        drug_split[d] = "val"
    for d in test_drugs:
        drug_split[d] = "test"

    split_indices: Dict[str, list] = {"train": [], "val": [], "test": []}
    for idx, row in df.iterrows():
        d = str(row["drug_id"])
        split_indices[drug_split.get(d, "train")].append(idx)

    result = {k: np.array(v, dtype=int) for k, v in split_indices.items()}
    result["_metadata"] = {
        "target_hop": target_hop,
        "actual_hop": actual_hop,
        "hop_distribution": {h: len(ds) for h, ds in sorted(drugs_by_hop.items())},
        "test_drug_hops": {
            d: hop_dist.get(d, -1) for d in sorted(test_drugs)
        },
    }

    logger.info(
        "edit_chain_cold: train=%d pairs (%d drugs), val=%d pairs (%d drugs), "
        "test=%d pairs (%d drugs), actual_hop=%d",
        len(result["train"]), len(train_drugs),
        len(result["val"]), len(val_drugs),
        len(result["test"]), len(test_drugs),
        actual_hop,
    )
    return result
