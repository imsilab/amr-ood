"""Tests for expanded drug reference helpers."""

import pandas as pd


def test_build_expanded_drug_reference_handles_aliases_combinations_and_exclusions():
    from amrood.data.drug_reference import build_expanded_drug_reference

    base_reference = pd.DataFrame({
        "drug_id": ["synercid", "sulfisoxazole", "penicillin", "ceftazidime"],
        "drug_name": ["synercid", "sulfisoxazole", "penicillin", "ceftazidime"],
        "smiles": ["SYN", "SUL", "PEN", "CEFT"],
    })

    def fake_fetcher(name: str, _session) -> str | None:
        return {
            "avibactam": "AVI",
            "cefatrizine": "CEFAT",
        }.get(name)

    reference, summary = build_expanded_drug_reference(
        base_reference,
        [
            "quinupristin-dalfopristin",
            "sulfafurazole",
            "benzylpenicillin",
            "cefatrizine",
            "ceftazidime-avibactam",
            "azidothymidine",
        ],
        smiles_fetcher=fake_fetcher,
    )

    lookup_to_id = dict(zip(reference["lookup_name"], reference["drug_id"]))
    lookup_to_smiles = dict(zip(reference["lookup_name"], reference["smiles"]))

    assert lookup_to_id["quinupristin-dalfopristin"] == "synercid"
    assert lookup_to_id["sulfafurazole"] == "sulfisoxazole"
    assert lookup_to_id["benzylpenicillin"] == "penicillin"
    assert lookup_to_id["cefatrizine"] == "cefatrizine"
    assert lookup_to_id["ceftazidime-avibactam"] == "ceftazidime_avibactam"
    assert lookup_to_smiles["ceftazidime-avibactam"] == "CEFT.AVI"

    assert "cefatrizine" in summary["added_canonical_drugs"]
    assert "ceftazidime-avibactam" in summary["added_canonical_drugs"]
    assert "azidothymidine" in summary["excluded_lookup_names"]
