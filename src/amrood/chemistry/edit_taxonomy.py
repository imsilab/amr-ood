"""Edit taxonomy: classify molecular edits into fine tokens and coarse families.

This is a *deterministic heuristic* for research benchmarking — not a complete
medicinal-chemistry parser.  The rules are intentionally simple so that
results are reproducible and easy to audit.
"""

import logging
from typing import Tuple

logger = logging.getLogger(__name__)

COARSE_FAMILIES = [
    "halogen_swap",
    "sidechain_substitution",
    "sidechain_extension_or_truncation",
    "heteroatom_swap",
    "ring_edit",
    "saturation_change",
    "stereo_edit",
    "acylation_or_deacylation",
    "charge_or_protonation_edit",
    "other_local_edit",
]

HALOGEN_ATOMS = {"F", "Cl", "Br", "I"}
HETEROATOMS = {"N", "O", "S", "P", "Se"}


def classify_edit(removed: str, added: str) -> Tuple[str, str]:
    """Classify an edit described by *removed* and *added* fragment strings.

    Returns ``(fine_token, coarse_family)``.

    Classification heuristic (evaluated in order):

    1. Both single halogens → ``halogen_swap``
    2. Both single heteroatoms → ``heteroatom_swap``
    3. One side is H (or empty) → ``sidechain_extension_or_truncation``
    4. Contains 'ring' or ring-size token → ``ring_edit``
    5. Contains 'C=O' / 'CO' / acyl pattern → ``acylation_or_deacylation``
    6. Stereo tokens (R/S, E/Z, @) → ``stereo_edit``
    7. Charge tokens (+, −) → ``charge_or_protonation_edit``
    8. Contains '=' or bond-order change → ``saturation_change``
    9. Non-H, non-halogen substituents of similar size → ``sidechain_substitution``
    10. Default → ``other_local_edit``
    """
    fine = f"{removed}->{added}"
    r, a = removed.strip(), added.strip()
    r_upper, a_upper = r.upper(), a.upper()

    # 1. Halogen swap
    if r_upper in HALOGEN_ATOMS and a_upper in HALOGEN_ATOMS:
        return fine, "halogen_swap"

    # 2. Heteroatom swap
    if r_upper in HETEROATOMS and a_upper in HETEROATOMS and r_upper != a_upper:
        return fine, "heteroatom_swap"

    # 3. Extension / truncation (one side is H or empty)
    if r_upper in ("H", "") or a_upper in ("H", ""):
        return fine, "sidechain_extension_or_truncation"

    # 4. Ring edit
    if "ring" in r.lower() or "ring" in a.lower():
        return fine, "ring_edit"

    # 5. Acylation
    acyl_tokens = {"C=O", "CO", "COH", "COOH", "C(=O)"}
    if any(tok in r_upper for tok in acyl_tokens) or any(tok in a_upper for tok in acyl_tokens):
        return fine, "acylation_or_deacylation"

    # 6. Stereo
    stereo_tokens = {"@", "/", "\\", "R", "S", "E", "Z"}
    if any(tok in r for tok in stereo_tokens) or any(tok in a for tok in stereo_tokens):
        return fine, "stereo_edit"

    # 7. Charge / protonation
    if any(ch in r for ch in "+-") or any(ch in a for ch in "+-"):
        return fine, "charge_or_protonation_edit"

    # 8. Saturation change
    if "=" in r or "=" in a or "#" in r or "#" in a:
        return fine, "saturation_change"

    # 9. Sidechain substitution (fallback for similar-size groups)
    if r and a and abs(len(r) - len(a)) <= 3:
        return fine, "sidechain_substitution"

    # 10. Default
    return fine, "other_local_edit"
