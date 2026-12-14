"""Drug-class-cold split: hold out entire pharmacological classes."""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Antibiotic classification rules ──────────────────────────────────
# Keys are drug-name substrings (lower-cased).  Order matters: first
# match wins.

_CLASS_RULES: List[tuple] = [
    # Beta-lactams — penicillins
    ("amoxicillin", "beta_lactam"), ("ampicillin", "beta_lactam"),
    ("piperacillin", "beta_lactam"), ("oxacillin", "beta_lactam"),
    ("methicillin", "beta_lactam"), ("nafcillin", "beta_lactam"),
    ("penicillin", "beta_lactam"), ("ticarcillin", "beta_lactam"),
    ("carbenicillin", "beta_lactam"), ("dicloxacillin", "beta_lactam"),
    ("cloxacillin", "beta_lactam"), ("flucloxacillin", "beta_lactam"),
    # Beta-lactams — cephalosporins
    ("cefazolin", "beta_lactam"), ("cephalexin", "beta_lactam"),
    ("cefoxitin", "beta_lactam"), ("cefuroxime", "beta_lactam"),
    ("cefotaxime", "beta_lactam"), ("ceftriaxone", "beta_lactam"),
    ("ceftazidime", "beta_lactam"), ("cefepime", "beta_lactam"),
    ("cefixime", "beta_lactam"), ("cefpodoxime", "beta_lactam"),
    ("cefdinir", "beta_lactam"), ("ceftaroline", "beta_lactam"),
    ("ceftolozane", "beta_lactam"), ("cefiderocol", "beta_lactam"),
    ("cephalothin", "beta_lactam"), ("cefaclor", "beta_lactam"),
    ("cefoperazone", "beta_lactam"), ("ceftiofur", "beta_lactam"),
    ("cefotetan", "beta_lactam"),
    # Beta-lactams — carbapenems
    ("meropenem", "beta_lactam"), ("imipenem", "beta_lactam"),
    ("ertapenem", "beta_lactam"), ("doripenem", "beta_lactam"),
    # Beta-lactams — monobactams
    ("aztreonam", "beta_lactam"),
    # Beta-lactamase inhibitor combos (still beta-lactam class)
    ("tazobactam", "beta_lactam"), ("sulbactam", "beta_lactam"),
    ("clavulan", "beta_lactam"), ("avibactam", "beta_lactam"),
    # Fluoroquinolones
    ("ciprofloxacin", "fluoroquinolone"), ("levofloxacin", "fluoroquinolone"),
    ("moxifloxacin", "fluoroquinolone"), ("norfloxacin", "fluoroquinolone"),
    ("ofloxacin", "fluoroquinolone"), ("gatifloxacin", "fluoroquinolone"),
    ("nalidixic", "fluoroquinolone"), ("enrofloxacin", "fluoroquinolone"),
    ("delafloxacin", "fluoroquinolone"),
    # Aminoglycosides
    ("gentamicin", "aminoglycoside"), ("amikacin", "aminoglycoside"),
    ("tobramycin", "aminoglycoside"), ("streptomycin", "aminoglycoside"),
    ("kanamycin", "aminoglycoside"), ("neomycin", "aminoglycoside"),
    ("netilmicin", "aminoglycoside"), ("spectinomycin", "aminoglycoside"),
    ("plazomicin", "aminoglycoside"),
    # Tetracyclines
    ("tetracycline", "tetracycline"), ("doxycycline", "tetracycline"),
    ("minocycline", "tetracycline"), ("tigecycline", "tetracycline"),
    ("eravacycline", "tetracycline"), ("omadacycline", "tetracycline"),
    # Macrolides
    ("erythromycin", "macrolide"), ("azithromycin", "macrolide"),
    ("clarithromycin", "macrolide"), ("telithromycin", "macrolide"),
    # Sulfonamides / folate inhibitors
    ("sulfamethoxazole", "sulfonamide"), ("trimethoprim", "sulfonamide"),
    ("sulfisoxazole", "sulfonamide"),
    # Glycopeptides
    ("vancomycin", "glycopeptide"), ("teicoplanin", "glycopeptide"),
    ("dalbavancin", "glycopeptide"), ("oritavancin", "glycopeptide"),
    ("telavancin", "glycopeptide"),
    # Phenicols
    ("chloramphenicol", "phenicol"), ("florfenicol", "phenicol"),
    # Oxazolidinones
    ("linezolid", "oxazolidinone"), ("tedizolid", "oxazolidinone"),
    # Polymyxins
    ("colistin", "polymyxin"), ("polymyxin", "polymyxin"),
    # Lipopeptides
    ("daptomycin", "lipopeptide"),
    # Nitroimidazoles
    ("metronidazole", "nitroimidazole"), ("nitrofurantoin", "nitroimidazole"),
    # Lincosamides
    ("clindamycin", "lincosamide"),
    # Rifamycins
    ("rifampin", "rifamycin"), ("rifampicin", "rifamycin"),
    ("rifaximin", "rifamycin"), ("rifabutin", "rifamycin"),
    # Fosfomycin
    ("fosfomycin", "fosfomycin"), ("phosphomycin", "fosfomycin"),
    # Fusidanes
    ("fusidic", "fusidane"),
    # Mupirocin
    ("mupirocin", "pleuromutilin"),
]


def build_drug_class_map(drugs_df: pd.DataFrame) -> Dict[str, str]:
    """Map each drug_id to a pharmacological class.

    Uses drug-name substring matching against ``_CLASS_RULES``.
    Unmatched drugs are labelled ``'other'``.
    """
    drug_class: Dict[str, str] = {}
    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    for _, row in drugs_df.iterrows():
        did = row["drug_id"]
        name = str(did).lower()
        matched = "other"
        for pattern, cls in _CLASS_RULES:
            if pattern in name:
                matched = cls
                break
        drug_class[did] = matched

    class_counts: Dict[str, int] = {}
    for cls in drug_class.values():
        class_counts[cls] = class_counts.get(cls, 0) + 1
    logger.info("build_drug_class_map: %d drugs → %s", len(drug_class), class_counts)
    return drug_class


def drug_class_cold_split(
    df: pd.DataFrame,
    drug_class_map: Dict[str, str],
    seed: int = 42,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_classes: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Split so that no drug class appears in more than one partition.

    Algorithm mirrors :func:`scaffold_cold_split` (greedy by deficit).
    Drugs classified as ``'other'`` are placed in the training set.

    Parameters
    ----------
    df : pairs DataFrame with ``drug_id`` column.
    drug_class_map : ``{drug_id: class_str}`` mapping.
    test_classes : if given, these classes are forced into the test set.
    """
    df = df.copy()
    df["_class"] = df["drug_id"].map(drug_class_map).fillna("other")

    # "other" always goes to train
    other_mask = df["_class"] == "other"
    other_idx = np.where(other_mask)[0]

    with_class = df[~other_mask]
    class_counts = with_class["_class"].value_counts()
    sorted_classes = class_counts.index.tolist()

    rng = np.random.RandomState(seed)
    rng.shuffle(sorted_classes)
    sorted_classes.sort(key=lambda c: -class_counts[c])

    n_total = len(with_class)
    target = {
        "train": int(n_total * train_frac),
        "val": int(n_total * val_frac),
        "test": n_total - int(n_total * train_frac) - int(n_total * val_frac),
    }
    current = {"train": 0, "val": 0, "test": 0}
    assignment: Dict[str, str] = {}

    # Force test classes first
    if test_classes:
        for cls in test_classes:
            if cls in class_counts.index:
                assignment[cls] = "test"
                current["test"] += int(class_counts[cls])

    for cls in sorted_classes:
        if cls in assignment:
            continue
        deficit = {k: target[k] - current[k] for k in target}
        best = max(deficit, key=deficit.get)  # type: ignore[arg-type]
        assignment[cls] = best
        current[best] += int(class_counts[cls])

    train_idx = list(other_idx)
    val_idx: List[int] = []
    test_idx: List[int] = []
    for idx, row in with_class.iterrows():
        part = assignment.get(row["_class"], "train")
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

    # Log class assignments
    class_split_map = {k: v for k, v in assignment.items()}
    logger.info(
        "drug_class_cold_split: train=%d, val=%d, test=%d, classes=%d, assignment=%s",
        len(split["train"]), len(split["val"]), len(split["test"]),
        len(sorted_classes), class_split_map,
    )
    return split
