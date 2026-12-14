"""Morgan / ECFP fingerprint computation."""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_fingerprint(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> Optional[np.ndarray]:
    """Compute a Morgan (ECFP) fingerprint as a numpy bit-vector."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return None


def compute_fingerprint_matrix(
    drugs_df: pd.DataFrame,
    radius: int = 2,
    n_bits: int = 2048,
) -> Tuple[List[str], np.ndarray]:
    """Compute fingerprints for all drugs.

    Returns ``(drug_ids, fp_matrix)`` where ``fp_matrix`` has shape
    ``(n_drugs, n_bits)``.  Drugs that fail fingerprinting are excluded.
    """
    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    ids, fps = [], []

    for _, row in drugs_df.iterrows():
        fp = compute_fingerprint(row[smiles_col], radius, n_bits)
        if fp is not None:
            ids.append(row["drug_id"])
            fps.append(fp)

    if not fps:
        logger.warning("No valid fingerprints computed")
        return [], np.empty((0, n_bits), dtype=np.float32)

    matrix = np.stack(fps)
    logger.info(
        "Fingerprint matrix: %d drugs, %d bits (radius=%d)", len(ids), n_bits, radius
    )
    return ids, matrix
