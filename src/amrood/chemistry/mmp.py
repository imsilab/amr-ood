"""Matched Molecular Pair (MMP) / local-edit detection.

Algorithm (scaffold-based)
--------------------------
1. Group drugs by Bemis-Murcko scaffold.
2. Within each group, enumerate all drug pairs.
3. For each pair, find the Maximum Common Substructure (MCS) via RDKit.
4. Fragments that differ between the two molecules are the "edits".
5. Classify each edit using :func:`edit_taxonomy.classify_edit`.

Algorithm (Tanimoto-based, extended)
------------------------------------
1. Compute pairwise Tanimoto similarity for all drugs.
2. Pairs above a threshold (default 0.4) are candidates.
3. For each candidate pair, compute MCS edits (same as above).
4. Merge with scaffold-based pairs (deduplicated).

This gives far more MMP pairs than scaffold-only, because drugs with
different scaffolds but high fingerprint similarity are also connected.

Fingerprint similarity here is Tanimoto on the radius-2, 2048-bit Morgan
fingerprint, thresholded at 0.4.  :func:`find_local_edit_pairs_extended` builds
the graph the local-edit split uses; the edit-supervised losses sample from the
scaffold arm alone (:func:`find_local_edit_pairs`).
"""

import itertools
import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .edit_taxonomy import classify_edit

logger = logging.getLogger(__name__)

_MAX_GROUP_SIZE = 50   # cap per-group pair enumeration
_MCS_TIMEOUT = 2       # seconds
_MAX_EDIT_SIZE = 20    # retain edges with e(a,b) <= 20


def _diff_fragments(mol_a, mol_b) -> Tuple[str, str, int]:
    """Return (removed, added, edit_size) by subtracting MCS.

    *edit_size* = total heavy atoms in differing fragments.
    Returns ``("unresolved", "unresolved", 0)`` on failure.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdFMCS

    try:
        mcs_result = rdFMCS.FindMCS(
            [mol_a, mol_b],
            timeout=_MCS_TIMEOUT,
            matchValences=True,
            ringMatchesRingOnly=True,
        )
        if mcs_result.canceled or mcs_result.numAtoms == 0:
            return "unresolved", "unresolved", 0

        mcs_mol = Chem.MolFromSmarts(mcs_result.smartsString)
        if mcs_mol is None:
            return "unresolved", "unresolved", 0

        # Atom indices NOT in MCS for each molecule
        match_a = mol_a.GetSubstructMatch(mcs_mol)
        match_b = mol_b.GetSubstructMatch(mcs_mol)

        if not match_a or not match_b:
            return "unresolved", "unresolved", 0

        diff_idx_a = set(range(mol_a.GetNumAtoms())) - set(match_a)
        diff_idx_b = set(range(mol_b.GetNumAtoms())) - set(match_b)

        def _frag_symbol(mol, indices):
            if not indices:
                return "H"
            symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in sorted(indices)]
            return "".join(symbols)

        removed = _frag_symbol(mol_a, diff_idx_a)
        added = _frag_symbol(mol_b, diff_idx_b)
        edit_size = len(diff_idx_a) + len(diff_idx_b)
        return removed, added, edit_size

    except Exception as exc:
        logger.debug("MCS diff failed: %s", exc)
        return "unresolved", "unresolved", 0


def find_local_edit_pairs(
    drugs_df: pd.DataFrame,
    scaffolds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Detect local-edit (MMP) pairs within scaffold groups.

    Parameters
    ----------
    drugs_df : DataFrame
        Must contain ``drug_id`` and ``smiles`` (or ``smiles_std``).
    scaffolds_df : DataFrame
        Output of :func:`scaffold.compute_scaffolds_table`
        (columns: ``drug_id``, ``scaffold``).

    Returns
    -------
    DataFrame with columns:
        drug_id_a, drug_id_b, scaffold_id, fine_edit_token,
        coarse_edit_family, edit_size, resolvable_flag
    """
    from rdkit import Chem

    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    smiles_map = dict(zip(drugs_df["drug_id"], drugs_df[smiles_col]))

    # Merge scaffold info
    drug_scaffold = scaffolds_df[scaffolds_df["scaffold"].notna()].copy()
    groups = drug_scaffold.groupby("scaffold")["drug_id"].apply(list)

    rows: List[dict] = []
    n_pairs_total = 0

    for scaffold, drug_ids in groups.items():
        if len(drug_ids) < 2:
            continue

        # Cap large groups
        if len(drug_ids) > _MAX_GROUP_SIZE:
            logger.info(
                "Scaffold group '%s' has %d drugs; capping to %d",
                scaffold, len(drug_ids), _MAX_GROUP_SIZE,
            )
            drug_ids = drug_ids[:_MAX_GROUP_SIZE]

        for id_a, id_b in itertools.combinations(drug_ids, 2):
            smi_a = smiles_map.get(id_a)
            smi_b = smiles_map.get(id_b)
            if smi_a is None or smi_b is None:
                continue

            mol_a = Chem.MolFromSmiles(smi_a)
            mol_b = Chem.MolFromSmiles(smi_b)
            if mol_a is None or mol_b is None:
                continue

            removed, added, edit_size = _diff_fragments(mol_a, mol_b)
            resolvable = removed != "unresolved"

            if resolvable:
                fine_token, coarse_family = classify_edit(removed, added)
            else:
                fine_token = "unresolved"
                coarse_family = "other_local_edit"

            rows.append({
                "drug_id_a": id_a,
                "drug_id_b": id_b,
                "scaffold_id": scaffold,
                "fine_edit_token": fine_token,
                "coarse_edit_family": coarse_family,
                "edit_size": edit_size,
                "resolvable_flag": resolvable,
            })
            n_pairs_total += 1

    result = pd.DataFrame(rows)
    n_resolved = result["resolvable_flag"].sum() if len(result) > 0 else 0
    logger.info(
        "Local edit pairs: %d total, %d resolvable, %d unresolved",
        n_pairs_total, n_resolved, n_pairs_total - n_resolved,
    )

    # Filter out spurious pairs with very large edits
    if len(result) > 0:
        n_before = len(result)
        result = result[result["edit_size"] <= _MAX_EDIT_SIZE].reset_index(drop=True)
        n_filtered = n_before - len(result)
        if n_filtered > 0:
            logger.info(
                "Filtered %d MMP pairs with edit_size > %d (kept %d)",
                n_filtered, _MAX_EDIT_SIZE, len(result),
            )

    return result


def find_tanimoto_edit_pairs(
    drugs_df: pd.DataFrame,
    min_tanimoto: float = 0.4,
    max_edit_size: int = _MAX_EDIT_SIZE,
) -> pd.DataFrame:
    """Detect MMP-like pairs via Tanimoto fingerprint similarity.

    Unlike :func:`find_local_edit_pairs`, this does NOT require shared
    Bemis-Murcko scaffolds.  Instead, any drug pair with Tanimoto
    similarity >= *min_tanimoto* is a candidate, and MCS diff is attempted.

    Returns the same schema as :func:`find_local_edit_pairs`, with
    ``scaffold_id`` set to ``"tanimoto_sim"``.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    drug_ids = drugs_df["drug_id"].tolist()
    smiles_list = drugs_df[smiles_col].tolist()

    # Parse molecules and compute fingerprints
    mols = {}
    fps = {}
    for did, smi in zip(drug_ids, smiles_list):
        if pd.isna(smi):
            continue
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        mols[did] = mol
        fps[did] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    valid_ids = list(mols.keys())
    n = len(valid_ids)
    logger.info("Tanimoto MMP: computing pairwise similarity for %d drugs", n)

    rows: List[dict] = []
    n_candidates = 0

    for i in range(n):
        for j in range(i + 1, n):
            id_a, id_b = valid_ids[i], valid_ids[j]
            sim = DataStructs.TanimotoSimilarity(fps[id_a], fps[id_b])
            if sim < min_tanimoto:
                continue

            n_candidates += 1
            removed, added, edit_size = _diff_fragments(mols[id_a], mols[id_b])
            resolvable = removed != "unresolved"

            if resolvable:
                fine_token, coarse_family = classify_edit(removed, added)
            else:
                fine_token = "unresolved"
                coarse_family = "other_local_edit"

            rows.append({
                "drug_id_a": id_a,
                "drug_id_b": id_b,
                "scaffold_id": "tanimoto_sim",
                "fine_edit_token": fine_token,
                "coarse_edit_family": coarse_family,
                "edit_size": edit_size,
                "resolvable_flag": resolvable,
                "tanimoto_sim": round(sim, 4),
            })

    result = pd.DataFrame(rows)
    logger.info(
        "Tanimoto MMP: %d candidate pairs (sim >= %.2f), %d resolvable",
        n_candidates,
        min_tanimoto,
        result["resolvable_flag"].sum() if len(result) > 0 else 0,
    )

    # Filter large edits
    if len(result) > 0:
        n_before = len(result)
        result = result[result["edit_size"] <= max_edit_size].reset_index(drop=True)
        n_filtered = n_before - len(result)
        if n_filtered > 0:
            logger.info(
                "Tanimoto MMP: filtered %d pairs with edit_size > %d (kept %d)",
                n_filtered, max_edit_size, len(result),
            )

    return result


def find_local_edit_pairs_extended(
    drugs_df: pd.DataFrame,
    scaffolds_df: pd.DataFrame,
    min_tanimoto: float = 0.4,
    max_edit_size: int = _MAX_EDIT_SIZE,
) -> pd.DataFrame:
    """Combine scaffold-based AND Tanimoto-based MMP detection.

    Returns the union of :func:`find_local_edit_pairs` and
    :func:`find_tanimoto_edit_pairs`, deduplicated by drug pair.
    Scaffold-based pairs take priority when both sources match.
    """
    scaffold_pairs = find_local_edit_pairs(drugs_df, scaffolds_df)
    tanimoto_pairs = find_tanimoto_edit_pairs(
        drugs_df, min_tanimoto=min_tanimoto, max_edit_size=max_edit_size,
    )

    if scaffold_pairs.empty:
        logger.info("Extended MMP: scaffold pairs empty, using tanimoto only (%d)", len(tanimoto_pairs))
        return tanimoto_pairs

    if tanimoto_pairs.empty:
        logger.info("Extended MMP: tanimoto pairs empty, using scaffold only (%d)", len(scaffold_pairs))
        return scaffold_pairs

    # Deduplicate: scaffold-based pairs take priority
    existing = set()
    for _, row in scaffold_pairs.iterrows():
        key = tuple(sorted([str(row["drug_id_a"]), str(row["drug_id_b"])]))
        existing.add(key)

    new_rows = []
    for _, row in tanimoto_pairs.iterrows():
        key = tuple(sorted([str(row["drug_id_a"]), str(row["drug_id_b"])]))
        if key not in existing:
            new_rows.append(row)

    if new_rows:
        # Drop tanimoto_sim column for consistency
        new_df = pd.DataFrame(new_rows)
        common_cols = [c for c in scaffold_pairs.columns if c in new_df.columns]
        combined = pd.concat(
            [scaffold_pairs[common_cols], new_df[common_cols]],
            ignore_index=True,
        )
    else:
        combined = scaffold_pairs

    n_scaffold = len(scaffold_pairs)
    n_new = len(combined) - n_scaffold
    n_drugs = len(
        set(combined["drug_id_a"].astype(str)) | set(combined["drug_id_b"].astype(str))
    )
    logger.info(
        "Extended MMP: %d scaffold + %d tanimoto-only = %d total pairs, %d drugs",
        n_scaffold, n_new, len(combined), n_drugs,
    )

    return combined
