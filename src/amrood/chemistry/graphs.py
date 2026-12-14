"""Molecular graph representations (scaffolded for graph encoder)."""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def mol_to_graph(smiles: str) -> Optional[Dict[str, np.ndarray]]:
    """Convert a SMILES string to a graph representation.

    Returns dict with:
    * ``node_features`` – ``(n_atoms, 6)`` array
      [atomic_num, degree, formal_charge, num_Hs, is_aromatic, is_in_ring]
    * ``edge_index`` – ``(2, n_edges)`` array (COO format, undirected)
    * ``edge_features`` – ``(n_edges, 6)`` array
      [single, double, triple, aromatic, is_conjugated, is_in_ring]

    Returns ``None`` if the SMILES cannot be parsed.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features
    node_feats = []
    for atom in mol.GetAtoms():
        node_feats.append([
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetTotalNumHs(),
            int(atom.GetIsAromatic()),
            int(atom.IsInRing()),
        ])
    node_features = np.array(node_feats, dtype=np.float32) if node_feats else np.empty((0, 6), dtype=np.float32)

    # Edges (undirected: add both directions)
    src, dst, edge_feats = [], [], []
    bond_type_map = {
        Chem.rdchem.BondType.SINGLE: [1, 0, 0, 0],
        Chem.rdchem.BondType.DOUBLE: [0, 1, 0, 0],
        Chem.rdchem.BondType.TRIPLE: [0, 0, 1, 0],
        Chem.rdchem.BondType.AROMATIC: [0, 0, 0, 1],
    }
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond_type_map.get(bond.GetBondType(), [0, 0, 0, 0])
        ef = bt + [int(bond.GetIsConjugated()), int(bond.IsInRing())]
        src += [i, j]
        dst += [j, i]
        edge_feats += [ef, ef]

    edge_index = np.array([src, dst], dtype=np.int64) if src else np.empty((2, 0), dtype=np.int64)
    edge_features = np.array(edge_feats, dtype=np.float32) if edge_feats else np.empty((0, 6), dtype=np.float32)

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
    }


def build_graph_dataset(
    drugs_df: "pd.DataFrame",
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build graph representations for all drugs.

    Returns ``{drug_id: graph_dict}``. Drugs that fail parsing are skipped.
    """
    smiles_col = "smiles_std" if "smiles_std" in drugs_df.columns else "smiles"
    graphs: Dict[str, Dict[str, np.ndarray]] = {}
    n_fail = 0

    for _, row in drugs_df.iterrows():
        g = mol_to_graph(row[smiles_col])
        if g is not None:
            graphs[row["drug_id"]] = g
        else:
            n_fail += 1

    logger.info("Graph dataset: %d drugs converted, %d failed", len(graphs), n_fail)
    return graphs
