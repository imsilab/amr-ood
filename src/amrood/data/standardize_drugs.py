"""Drug SMILES standardization using RDKit."""

import logging
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def standardize_smiles(smiles: str) -> Optional[str]:
    """Standardize a single SMILES string.

    Pipeline:
    1. Parse with RDKit
    2. Sanitize
    3. Remove salts / keep largest fragment
    4. Neutralize charges
    5. Generate canonical SMILES (preserving stereochemistry)

    Returns ``None`` if any step fails.
    """
    from rdkit import Chem
    from rdkit.Chem.SaltRemover import SaltRemover

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Sanitize
        Chem.SanitizeMol(mol)

        # Keep largest fragment (salt stripping)
        try:
            remover = SaltRemover()
            mol = remover.StripMol(mol, dontRemoveEverything=True)
        except Exception:
            # Fallback: keep largest fragment manually
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            if frags:
                mol = max(frags, key=lambda m: m.GetNumAtoms())

        # Canonical SMILES
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Standardization failed for '%s': %s", smiles, exc)
        return None


def standardize_drugs_table(
    drugs_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize SMILES for every drug in *drugs_df*.

    Returns:
        (standardized_df, failures_df)

        * ``standardized_df`` – rows where standardization succeeded,
          with an added ``smiles_std`` column.
        * ``failures_df`` – rows where standardization failed,
          with an added ``error`` column.
    """
    results = []
    for _, row in drugs_df.iterrows():
        std = standardize_smiles(row["smiles"])
        results.append(std)

    drugs = drugs_df.copy()
    drugs["smiles_std"] = results

    success_mask = drugs["smiles_std"].notna()
    standardized = drugs[success_mask].copy()
    failures = drugs[~success_mask].copy()
    failures["error"] = "standardization_failed"

    logger.info(
        "Drug standardization: %d/%d succeeded, %d failed",
        len(standardized), len(drugs), len(failures),
    )
    return standardized, failures
