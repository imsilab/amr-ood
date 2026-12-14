"""PyTorch datasets for AMR prediction and edit-pair regularisation."""

import itertools
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class AMRDataset(Dataset):
    """PyTorch Dataset for AMR prediction.

    Parameters
    ----------
    bacteria_features : (n, bact_dim) array
    drug_features : (n, drug_dim) array
    labels : (n,) array
    group_ids : optional (n,) integer group assignments
    sample_ids : optional list of (isolate_id, drug_id) tuples
    """

    def __init__(
        self,
        bacteria_features: np.ndarray,
        drug_features: np.ndarray,
        labels: np.ndarray,
        group_ids: Optional[np.ndarray] = None,
        sample_ids: Optional[List[Tuple[str, str]]] = None,
        drug_indices: Optional[np.ndarray] = None,
    ):
        n = len(labels)
        assert len(bacteria_features) == n and len(drug_features) == n

        self.bacteria_features = torch.as_tensor(bacteria_features, dtype=torch.float32)
        self.drug_features = torch.as_tensor(drug_features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.group_ids = torch.as_tensor(group_ids, dtype=torch.long) if group_ids is not None else None
        self.sample_ids = sample_ids
        self.drug_indices = torch.as_tensor(drug_indices, dtype=torch.long) if drug_indices is not None else None

        logger.info("AMRDataset: %d samples, bact_dim=%d, drug_dim=%d",
                     n, self.bacteria_features.shape[1], self.drug_features.shape[1])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item: Dict[str, torch.Tensor] = {
            "bacteria": self.bacteria_features[idx],
            "drug": self.drug_features[idx],
            "label": self.labels[idx],
        }
        if self.group_ids is not None:
            item["group"] = self.group_ids[idx]
        if self.drug_indices is not None:
            item["drug_idx"] = self.drug_indices[idx]
        # Row index, used by ALC train-time logit adjustment to look up the
        # per-sample prior bias. Cheap and harmless for other losses.
        item["row_idx"] = torch.as_tensor(idx, dtype=torch.long)
        return item


class EditPairDataset:
    """Index of same-isolate, local-edit pairs for regularisation.

    For each edit pair ``(drug_a, drug_b)``, finds isolates that have BOTH
    drugs observed in the dataset.

    Attributes
    ----------
    same_pairs : list of (idx_a, idx_b)
        Both samples have the same binary label.
    diff_pairs : list of (idx_a, idx_b, higher_idx, lower_idx)
        Samples have different labels; ``higher_idx`` has ``label=1``.
    """

    def __init__(
        self,
        sample_ids: List[Tuple[str, str]],
        labels: np.ndarray,
        edit_pairs_df: "pd.DataFrame",
    ):
        self.same_pairs: List[Tuple[int, int]] = []
        self.diff_pairs: List[Tuple[int, int, int, int]] = []
        self._rng = np.random.RandomState(42)

        # (isolate_id, drug_id) -> dataset index
        lookup: Dict[Tuple[str, str], int] = {sid: i for i, sid in enumerate(sample_ids)}

        # isolate_id -> set of drug_ids
        iso_drugs: Dict[str, set] = defaultdict(set)
        for iso, drug in sample_ids:
            iso_drugs[iso].add(drug)

        # Symmetric edit pair set
        edit_set: set = set()
        for _, row in edit_pairs_df.iterrows():
            a, b = row["drug_id_a"], row["drug_id_b"]
            edit_set.add((a, b))
            edit_set.add((b, a))

        visited: set = set()
        for iso, drugs in iso_drugs.items():
            for a, b in edit_set:
                if a >= b:  # avoid duplicates
                    continue
                if a not in drugs or b not in drugs:
                    continue
                key = (iso, a, b)
                if key in visited:
                    continue
                visited.add(key)

                idx_a = lookup[(iso, a)]
                idx_b = lookup[(iso, b)]
                la, lb = labels[idx_a], labels[idx_b]

                if la == lb:
                    self.same_pairs.append((idx_a, idx_b))
                else:
                    hi, lo = (idx_a, idx_b) if la > lb else (idx_b, idx_a)
                    self.diff_pairs.append((idx_a, idx_b, hi, lo))

        logger.info("EditPairDataset: %d same, %d diff pairs", len(self.same_pairs), len(self.diff_pairs))

    def sample_same_pairs(self, n: int) -> List[Tuple[int, int]]:
        if not self.same_pairs:
            return []
        idx = self._rng.choice(len(self.same_pairs), size=min(n, len(self.same_pairs)), replace=True)
        return [self.same_pairs[i] for i in idx]

    def sample_diff_pairs(self, n: int) -> List[Tuple[int, int, int, int]]:
        if not self.diff_pairs:
            return []
        idx = self._rng.choice(len(self.diff_pairs), size=min(n, len(self.diff_pairs)), replace=True)
        return [self.diff_pairs[i] for i in idx]


class DrugSimilarityPairDataset:
    """Same-isolate drug pairs weighted by continuous Tanimoto similarity.

    Unlike :class:`EditPairDataset` which only covers MMP pairs (binary
    relationship), this dataset covers **all** drug pairs above a minimum
    similarity threshold with continuous Tanimoto weights.

    This enables graph-Laplacian regularisation: similar drugs tested on
    the same bacterium should produce similar predictions, with the
    constraint strength proportional to structural similarity.

    Attributes
    ----------
    weighted_pairs : list of (idx_a, idx_b, tanimoto_weight)
        Same-isolate drug pairs with their Tanimoto similarity.
    weighted_diff_pairs : list of (idx_a, idx_b, hi_idx, lo_idx, tanimoto_weight)
        Same-isolate, different-label drug pairs with direction + weight.
    """

    def __init__(
        self,
        sample_ids: List[Tuple[str, str]],
        labels: np.ndarray,
        fp_matrix: np.ndarray,
        fp_map: Dict[str, int],
        min_tanimoto: float = 0.1,
        max_pairs: int = 500_000,
    ):
        self.weighted_pairs: List[Tuple[int, int, float]] = []
        self.weighted_diff_pairs: List[Tuple[int, int, int, int, float]] = []
        self._rng = np.random.RandomState(42)

        # 1. Compute drug-drug Tanimoto for unique drugs in this dataset
        unique_drugs = sorted({d for _, d in sample_ids})
        drug_sim: Dict[Tuple[str, str], float] = {}

        for da, db in itertools.combinations(unique_drugs, 2):
            if da not in fp_map or db not in fp_map:
                continue
            fp_a = fp_matrix[fp_map[da]].astype(np.float64)
            fp_b = fp_matrix[fp_map[db]].astype(np.float64)
            dot = np.dot(fp_a, fp_b)
            denom = fp_a.sum() + fp_b.sum() - dot
            sim = float(dot / denom) if denom > 0 else 0.0
            if sim >= min_tanimoto:
                drug_sim[(da, db)] = sim
                drug_sim[(db, da)] = sim

        logger.info(
            "DrugSimilarityPairDataset: %d drug pairs with Tanimoto >= %.2f "
            "(out of %d possible)",
            len(drug_sim) // 2, min_tanimoto,
            len(unique_drugs) * (len(unique_drugs) - 1) // 2,
        )

        if not drug_sim:
            logger.warning("No drug pairs above min_tanimoto threshold")
            return

        # 2. Build isolate → {drug_id: sample_index} lookup
        lookup: Dict[Tuple[str, str], int] = {
            sid: i for i, sid in enumerate(sample_ids)
        }
        iso_drugs: Dict[str, set] = defaultdict(set)
        for iso, drug in sample_ids:
            iso_drugs[iso].add(drug)

        # 3. Enumerate same-isolate drug pairs with Tanimoto weights
        count = 0
        for iso, drugs in iso_drugs.items():
            drug_list = sorted(drugs)
            for i in range(len(drug_list)):
                for j in range(i + 1, len(drug_list)):
                    da, db = drug_list[i], drug_list[j]
                    w = drug_sim.get((da, db))
                    if w is None:
                        continue

                    idx_a = lookup[(iso, da)]
                    idx_b = lookup[(iso, db)]
                    la, lb = labels[idx_a], labels[idx_b]

                    self.weighted_pairs.append((idx_a, idx_b, w))

                    if la != lb:
                        hi, lo = (idx_a, idx_b) if la > lb else (idx_b, idx_a)
                        self.weighted_diff_pairs.append(
                            (idx_a, idx_b, hi, lo, w)
                        )

                    count += 1
                    if count >= max_pairs:
                        break
                if count >= max_pairs:
                    break
            if count >= max_pairs:
                break

        logger.info(
            "DrugSimilarityPairDataset: %d weighted pairs, %d diff-label pairs",
            len(self.weighted_pairs), len(self.weighted_diff_pairs),
        )

    def sample_weighted_pairs(
        self, n: int,
    ) -> Tuple[List[int], List[int], "torch.Tensor"]:
        """Sample *n* pairs; return (indices_a, indices_b, weights)."""
        if not self.weighted_pairs:
            return [], [], torch.tensor([])
        idx = self._rng.choice(
            len(self.weighted_pairs),
            size=min(n, len(self.weighted_pairs)),
            replace=True,
        )
        ia = [self.weighted_pairs[i][0] for i in idx]
        ib = [self.weighted_pairs[i][1] for i in idx]
        ws = torch.tensor(
            [self.weighted_pairs[i][2] for i in idx], dtype=torch.float32,
        )
        return ia, ib, ws

    def sample_weighted_diff_pairs(
        self, n: int,
    ) -> Tuple[List[int], List[int], "torch.Tensor", "torch.Tensor"]:
        """Sample *n* diff-label pairs; return (hi_idx, lo_idx, weights, distances)."""
        if not self.weighted_diff_pairs:
            return [], [], torch.tensor([]), torch.tensor([])
        idx = self._rng.choice(
            len(self.weighted_diff_pairs),
            size=min(n, len(self.weighted_diff_pairs)),
            replace=True,
        )
        hi = [self.weighted_diff_pairs[i][2] for i in idx]
        lo = [self.weighted_diff_pairs[i][3] for i in idx]
        ws = torch.tensor(
            [self.weighted_diff_pairs[i][4] for i in idx], dtype=torch.float32,
        )
        ds = 1.0 - ws  # structural distance = 1 − Tanimoto
        return hi, lo, ws, ds
