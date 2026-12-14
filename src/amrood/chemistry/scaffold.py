"""Bemis–Murcko scaffold computation."""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def compute_scaffold(smiles: str) -> Optional[str]:
    """Compute the Bemis–Murcko scaffold SMILES for a molecule.

    Returns ``None`` if the computation fails.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(core)
    except Exception:
        return None


def compute_scaffolds_table(drugs_df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``scaffold`` column to the drugs DataFrame.

    Uses ``smiles_std`` if available, otherwise ``smiles``.

    Returns a DataFrame with columns: ``drug_id``, ``smiles``, ``scaffold``.
    """
    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    scaffolds = drugs_df[smiles_col].apply(compute_scaffold)

    result = pd.DataFrame({
        "drug_id": drugs_df["drug_id"].values,
        "smiles": drugs_df[smiles_col].values,
        "scaffold": scaffolds.values,
    })

    n_ok = result["scaffold"].notna().sum()
    n_fail = len(result) - n_ok
    logger.info("Scaffolds computed: %d succeeded, %d failed", n_ok, n_fail)

    # Scaffold family summary
    if n_ok > 0:
        family_counts = result["scaffold"].value_counts()
        logger.info(
            "Scaffold families: %d unique scaffolds, top-5: %s",
            len(family_counts),
            family_counts.head(5).to_dict(),
        )
    return result
