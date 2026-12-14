"""Helpers for building an expanded antimicrobial drug reference."""

from __future__ import annotations

import time
import re
from typing import Callable, Iterable
from urllib.parse import quote

import pandas as pd
import requests


SmilesFetcher = Callable[[str, requests.Session | None], str | None]


EXCLUDED_LOOKUP_NAMES = {
    "azidothymidine",
    "fluconazole",
    "trimethoprim-sulfobactam",
    "voriconazole",
}

CANONICAL_NAME_ALIASES = {
    "benzylpenicillin": "penicillin",
    "cephalexin": "cefalexin",
    "cephalothin": "cefalotin",
    "quinupristin-dalfopristin": "synercid",
    "sulfafurazole": "sulfisoxazole",
}

COMBINATION_COMPONENTS = {
    "cefotaxime-clavulanic acid": ["cefotaxime", "clavulanic acid"],
    "cefpodoxime-clavulanic acid": ["cefpodoxime", "clavulanic acid"],
    "ceftazidime-avibactam": ["ceftazidime", "avibactam"],
    "ceftazidime-clavulanic acid": ["ceftazidime", "clavulanic acid"],
    "imipenem-relebactam": ["imipenem", "relebactam"],
    "meropenem-vaborbactam": ["meropenem", "vaborbactam"],
    "penicillin-clavulanic acid": ["penicillin", "clavulanic acid"],
}

QUERY_ALIASES = {
    "ceftazidime-avibactam": ["ceftazidime avibactam"],
    "imipenem-relebactam": ["imipenem relebactam"],
    "meropenem-vaborbactam": ["meropenem vaborbactam"],
    "penicillin-clavulanic acid": ["benzylpenicillin clavulanic acid"],
    "pentizidone": ["pentizidone"],
}


def normalize_name(name: object) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def make_drug_id(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize_name(name)).strip("_")


def canonicalize_lookup_name(name: object) -> str | None:
    lookup = normalize_name(name)
    if not lookup:
        return None
    if lookup in EXCLUDED_LOOKUP_NAMES:
        return None
    return CANONICAL_NAME_ALIASES.get(lookup, lookup)


def candidate_query_names(name: str) -> list[str]:
    base = normalize_name(name)
    variants = [
        base,
        base.replace("-", " "),
        base.replace("-", "/"),
        base.replace("/", "-"),
        base.replace("/", " "),
    ]
    variants.extend(QUERY_ALIASES.get(base, []))
    return _unique_preserve_order(v for v in variants if v)


def build_expanded_drug_reference(
    base_reference: pd.DataFrame,
    candidate_names: Iterable[object],
    *,
    session: requests.Session | None = None,
    request_pause: float = 0.0,
    smiles_fetcher: SmilesFetcher | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return a lookup-aware drug reference that covers new candidate names."""
    fetcher = smiles_fetcher or pubchem_smiles_lookup
    sess = session or requests_session()
    records: list[dict[str, object]] = []
    lookup_seen: set[str] = set()
    canonical_rows: dict[str, dict[str, object]] = {}
    resolution_cache: dict[str, tuple[str | None, str | None, str | None]] = {}
    excluded: list[str] = []
    unresolved: list[str] = []
    added_canonical: list[str] = []
    alias_rows = 0

    for _, row in base_reference.iterrows():
        drug_id = str(row["drug_id"])
        drug_name = str(row["drug_name"])
        smiles = row["smiles"]
        lookup = normalize_name(row["lookup_name"] if "lookup_name" in row and pd.notna(row["lookup_name"]) else drug_name)
        canonical = normalize_name(drug_name)
        canonical_rows.setdefault(
            canonical,
            {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "smiles": smiles,
            },
        )
        if lookup in lookup_seen:
            continue
        lookup_seen.add(lookup)
        records.append(
            {
                "lookup_name": lookup,
                "drug_id": drug_id,
                "drug_name": drug_name,
                "smiles": smiles,
                "resolution_source": row["resolution_source"] if "resolution_source" in row else "existing_reference",
                "query_used": row["query_used"] if "query_used" in row else pd.NA,
            }
        )

    for raw_name in _unique_preserve_order(candidate_names):
        lookup = normalize_name(raw_name)
        if not lookup or lookup in lookup_seen:
            continue

        canonical = canonicalize_lookup_name(lookup)
        if canonical is None:
            excluded.append(lookup)
            continue

        if canonical in canonical_rows:
            row = canonical_rows[canonical]
            records.append(
                {
                    "lookup_name": lookup,
                    "drug_id": row["drug_id"],
                    "drug_name": row["drug_name"],
                    "smiles": row["smiles"],
                    "resolution_source": "alias_existing",
                    "query_used": canonical,
                }
            )
            lookup_seen.add(lookup)
            alias_rows += 1
            continue

        smiles, query_used, resolution_source = resolve_smiles_for_name(
            canonical,
            session=sess,
            request_pause=request_pause,
            smiles_fetcher=fetcher,
            cache=resolution_cache,
            known_canonical_rows=canonical_rows,
        )
        if smiles is None:
            unresolved.append(lookup)
            continue

        canonical_row = {
            "drug_id": make_drug_id(canonical),
            "drug_name": canonical,
            "smiles": smiles,
        }
        canonical_rows[canonical] = canonical_row
        if canonical not in lookup_seen:
            records.append(
                {
                    "lookup_name": canonical,
                    **canonical_row,
                    "resolution_source": resolution_source,
                    "query_used": query_used,
                }
            )
            lookup_seen.add(canonical)
        added_canonical.append(canonical)

        if lookup != canonical and lookup not in lookup_seen:
            records.append(
                {
                    "lookup_name": lookup,
                    **canonical_row,
                    "resolution_source": "alias_new",
                    "query_used": canonical,
                }
            )
            lookup_seen.add(lookup)
            alias_rows += 1

    ref = pd.DataFrame(records).sort_values(["drug_id", "lookup_name"]).reset_index(drop=True)
    summary = {
        "base_lookup_rows": int(len(base_reference)),
        "input_candidates": int(len({normalize_name(name) for name in candidate_names if normalize_name(name)})),
        "output_lookup_rows": int(len(ref)),
        "canonical_drugs": int(ref["drug_id"].nunique()) if len(ref) else 0,
        "added_canonical_drugs": sorted(set(added_canonical)),
        "alias_rows_added": int(alias_rows),
        "excluded_lookup_names": sorted(set(excluded)),
        "unresolved_lookup_names": sorted(set(unresolved)),
    }
    return ref, summary


def resolve_smiles_for_name(
    canonical_name: str,
    *,
    session: requests.Session | None = None,
    request_pause: float = 0.0,
    smiles_fetcher: SmilesFetcher | None = None,
    cache: dict[str, tuple[str | None, str | None, str | None]] | None = None,
    known_canonical_rows: dict[str, dict[str, object]] | None = None,
) -> tuple[str | None, str | None, str | None]:
    fetcher = smiles_fetcher or pubchem_smiles_lookup
    memo = cache if cache is not None else {}
    known = known_canonical_rows if known_canonical_rows is not None else {}
    if canonical_name in memo:
        return memo[canonical_name]

    if canonical_name in known:
        row = known[canonical_name]
        result = (str(row["smiles"]), canonical_name, "existing_reference")
        memo[canonical_name] = result
        return result

    if canonical_name in COMBINATION_COMPONENTS:
        component_smiles: list[str] = []
        query_used_parts: list[str] = []
        for component in COMBINATION_COMPONENTS[canonical_name]:
            component_canonical = canonicalize_lookup_name(component)
            if component_canonical is None:
                result = (None, None, None)
                memo[canonical_name] = result
                return result
            if component_canonical in known:
                component_smiles.append(str(known[component_canonical]["smiles"]))
                query_used_parts.append(component_canonical)
                continue
            comp_smiles, comp_query, _ = resolve_smiles_for_name(
                component_canonical,
                session=session,
                request_pause=request_pause,
                smiles_fetcher=fetcher,
                cache=memo,
                known_canonical_rows=known,
            )
            if comp_smiles is None:
                result = (None, None, None)
                memo[canonical_name] = result
                return result
            component_smiles.append(comp_smiles)
            query_used_parts.append(comp_query or component_canonical)
        result = (".".join(component_smiles), ";".join(query_used_parts), "combination_components")
        memo[canonical_name] = result
        return result

    sess = session or requests_session()
    for query_name in candidate_query_names(canonical_name):
        smiles = fetcher(query_name, sess)
        if smiles:
            result = (smiles, query_name, "pubchem")
            memo[canonical_name] = result
            return result
        if request_pause > 0:
            time.sleep(request_pause)

    result = (None, None, None)
    memo[canonical_name] = result
    return result


def requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "amr-struct-ood-drug-reference/1.0"})
    return session


def pubchem_smiles_lookup(name: str, session: requests.Session | None = None) -> str | None:
    sess = session or requests_session()
    encoded = quote(name, safe="")
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{encoded}/property/CanonicalSMILES,ConnectivitySMILES/JSON"
    )
    resp = sess.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    props = resp.json()["PropertyTable"]["Properties"][0]
    return props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")


def _unique_preserve_order(items: Iterable[object]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = normalize_name(item)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out
