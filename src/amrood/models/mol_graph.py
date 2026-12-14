"""Convert SMILES strings to PyTorch Geometric molecular graphs.

Atom features (39-dim):
    atomic_num one-hot (13), degree one-hot (7), formal_charge one-hot (5),
    num_Hs one-hot (5), hybridization one-hot (6), is_aromatic (1),
    is_in_ring (1), chirality one-hot (1: unspecified / CW / CCW)

Bond features (12-dim):
    bond_type one-hot (4), is_conjugated (1), is_in_ring (1),
    stereo one-hot (6)
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from rdkit import Chem

logger = logging.getLogger(__name__)

# Canonical atom types for drug molecules
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 34, 14]  # C N O F P S Cl Br I B Se Si
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRALITY_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
STEREO_LIST = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

NODE_FEAT_DIM = 13 + 7 + 5 + 5 + 6 + 1 + 1 + 3  # = 41
EDGE_FEAT_DIM = 4 + 1 + 1 + 6  # = 12


def _one_hot(val, options: list) -> List[int]:
    vec = [0] * (len(options) + 1)  # +1 for "other"
    try:
        idx = options.index(val)
    except ValueError:
        idx = len(options)
    vec[idx] = 1
    return vec


def atom_features(atom: Chem.Atom) -> List[float]:
    """Compute atom feature vector (41-dim)."""
    feats = []
    feats += _one_hot(atom.GetAtomicNum(), ATOM_LIST)        # 13
    feats += _one_hot(atom.GetTotalDegree(), list(range(7)))  # 7 (0-6)
    feats += _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])  # 5 (but +1 other = 6)
    feats += _one_hot(atom.GetTotalNumHs(), list(range(5)))   # 5 (0-4)
    feats += _one_hot(atom.GetHybridization(), HYBRIDIZATION_LIST)  # 7
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.append(1.0 if atom.IsInRing() else 0.0)
    feats += _one_hot(atom.GetChiralTag(), CHIRALITY_LIST)    # 4
    return feats


def bond_features(bond: Chem.Bond) -> List[float]:
    """Compute bond feature vector (12-dim)."""
    feats = []
    feats += _one_hot(bond.GetBondType(), BOND_TYPES)       # 5
    feats.append(1.0 if bond.GetIsConjugated() else 0.0)
    feats.append(1.0 if bond.IsInRing() else 0.0)
    feats += _one_hot(bond.GetStereo(), STEREO_LIST)        # 7
    return feats


def smiles_to_graph(smiles: str) -> Optional["torch_geometric.data.Data"]:
    """Convert a SMILES string to a PyG Data object.

    Returns None if SMILES is invalid or the molecule has no atoms.
    """
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    # Node features
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float32)

    # Edge index + edge features (undirected: both directions)
    edge_idx, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_idx += [[i, j], [j, i]]
        edge_attr += [bf, bf]

    if edge_idx:
        edge_index = torch.tensor(edge_idx, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, len(bond_features(None)) if mol.GetNumBonds() > 0 else EDGE_FEAT_DIM), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_drug_graph_bank(
    drugs_df: "pd.DataFrame",
) -> Dict[str, "torch_geometric.data.Data"]:
    """Build a dict mapping drug_id → PyG Data for all drugs.

    Parameters
    ----------
    drugs_df : DataFrame with columns ``drug_id`` and ``smiles``.

    Returns
    -------
    dict[str, Data]
        Mapping from drug_id to molecular graph.
    """
    bank: Dict[str, "torch_geometric.data.Data"] = {}
    failed = []

    for _, row in drugs_df.iterrows():
        drug_id = row["drug_id"]
        smiles = row.get("standardized_smiles", row.get("smiles", ""))
        if not smiles or (isinstance(smiles, float) and np.isnan(smiles)):
            failed.append(drug_id)
            continue
        g = smiles_to_graph(str(smiles))
        if g is None:
            failed.append(drug_id)
        else:
            bank[drug_id] = g

    logger.info("Drug graph bank: %d graphs built, %d failed", len(bank), len(failed))
    if failed:
        logger.warning("Failed drugs: %s", failed[:10])
    return bank


# Compute actual feature dims from a test molecule
def get_feature_dims():
    """Return (node_feat_dim, edge_feat_dim) by featurizing a test molecule."""
    mol = Chem.MolFromSmiles("CC")
    a = atom_features(mol.GetAtomWithIdx(0))
    b = bond_features(mol.GetBondWithIdx(0))
    return len(a), len(b)
