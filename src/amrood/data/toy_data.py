"""Generate synthetic toy data for smoke testing."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import save_table, ensure_dir

logger = logging.getLogger(__name__)

# Real, valid SMILES for toy drugs
_TOY_SMILES = [
    ("Drug_001", "CCO"),                                   # ethanol
    ("Drug_002", "c1ccccc1"),                              # benzene
    ("Drug_003", "CC(=O)O"),                               # acetic acid
    ("Drug_004", "c1ccc(O)cc1"),                           # phenol
    ("Drug_005", "c1ccc(N)cc1"),                           # aniline
    ("Drug_006", "c1ccc(Cl)cc1"),                          # chlorobenzene
    ("Drug_007", "c1ccc(F)cc1"),                           # fluorobenzene
    ("Drug_008", "c1ccc(Br)cc1"),                          # bromobenzene
    ("Drug_009", "CC(=O)Nc1ccc(O)cc1"),                    # acetaminophen-like
    ("Drug_010", "c1ccc2c(c1)cccc2"),                      # naphthalene
    ("Drug_011", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),        # ibuprofen-like
    ("Drug_012", "c1cc(O)c(O)cc1"),                        # catechol
    ("Drug_013", "c1ccc(S)cc1"),                           # thiophenol
    ("Drug_014", "CC(=O)Oc1ccccc1C(=O)O"),                # aspirin
    ("Drug_015", "c1cnc2ccccc2c1"),                        # quinoline
]

_TOY_SPECIES = [
    "Escherichia coli",
    "Klebsiella pneumoniae",
    "Staphylococcus aureus",
]


def generate_toy_data(
    output_dir: Path,
    n_isolates: int = 50,
    n_drugs: int = 10,
    n_genome_features: int = 100,
    seed: int = 42,
) -> None:
    """Generate synthetic toy data for smoke testing.

    Creates drugs.csv, isolates.csv, pairs.csv, genome_features.csv
    under *output_dir*.
    """
    rng = np.random.RandomState(seed)
    output_dir = ensure_dir(Path(output_dir))
    n_drugs = min(n_drugs, len(_TOY_SMILES))

    # --- drugs ---
    drugs = pd.DataFrame({
        "drug_id": [t[0] for t in _TOY_SMILES[:n_drugs]],
        "drug_name": [t[0] for t in _TOY_SMILES[:n_drugs]],
        "smiles": [t[1] for t in _TOY_SMILES[:n_drugs]],
        "is_single_agent": True,
    })
    save_table(drugs, output_dir / "drugs.csv")

    # --- isolates ---
    isolates = pd.DataFrame({
        "isolate_id": [f"ISO_{i:04d}" for i in range(n_isolates)],
        "species": [_TOY_SPECIES[i % len(_TOY_SPECIES)] for i in range(n_isolates)],
        "lineage": [f"L{i % 5}" for i in range(n_isolates)],
    })
    save_table(isolates, output_dir / "isolates.csv")

    # --- pairs ---
    rows = []
    for iso_id in isolates["isolate_id"]:
        for drug_id in drugs["drug_id"]:
            label = rng.binomial(1, 0.4)  # ~60% S, 40% R
            rows.append({
                "isolate_id": iso_id,
                "drug_id": drug_id,
                "label_bin": label,
            })
    pairs = pd.DataFrame(rows)
    save_table(pairs, output_dir / "pairs.csv")

    # --- genome features ---
    feat_names = [f"gene_{i:04d}" for i in range(n_genome_features)]
    data = rng.binomial(1, 0.1, size=(n_isolates, n_genome_features)).astype(np.int8)
    gf = pd.DataFrame(data, columns=feat_names)
    gf.insert(0, "isolate_id", isolates["isolate_id"].values)
    save_table(gf, output_dir / "genome_features.csv")

    logger.info(
        "Toy data generated in %s: %d isolates, %d drugs, %d pairs, %d genome features",
        output_dir, n_isolates, n_drugs, len(pairs), n_genome_features,
    )
