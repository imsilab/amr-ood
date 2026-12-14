# Data Pipeline

Scripts to reproduce the `merged_v6` dataset from public sources.

```
scripts/data/
├── download/    # External API → raw files
├── enrich/      # Add metadata (dates, genome features, SMILES)
��── build/       # Process + merge → final unified dataset
```

## Step 1: Download

```bash
python scripts/data/download/download_bvbrc.py
python scripts/data/download/download_bvbrc_eskape_full.py
python scripts/data/download/download_bvbrc_expansion.py
python scripts/data/download/download_bvbrc_tb_expansion.py
python scripts/data/download/download_cold_drug_expansion.py
python scripts/data/download/download_ebi_amr_portal.py
python scripts/data/download/download_ncbi_ast.py
python scripts/data/download/download_ncbi_pathogen_ast.py
```

## Step 2: Enrich

```bash
python scripts/data/enrich/fetch_bvbrc_collection_dates.py
python scripts/data/enrich/fetch_ncbi_collection_dates.py
python scripts/data/enrich/fetch_ncbi_genome_features.py
python scripts/data/enrich/fetch_ncbi_amrfinder_features.py
python scripts/data/enrich/fill_all_genome_features.py
```

## Step 3: Build

```bash
python scripts/data/build/build_merged_v5.py
python scripts/data/build/build_merged_v6.py
```

## Sources

| Source | Isolates | Description |
|--------|----------|-------------|
| BV-BRC (all) | ~200k | ESKAPE + E.coli + TB + cold drug |
| EBI AMR Portal | ~30k | European clinical isolates |
| NCBI AST | ~15k | NCBI antibiogram tables |
| NCBI Pathogen | ~30k | Pathogen Detection FTP |
| ARMD Stanford | ~5k | Clinical dataset |
| Arcadia E.coli | ~7k | Arcadia Science |

## Output

`data/merged_v6/raw/` (4 files):
- `drugs.csv` — drug_id, name, smiles, drug_class
- `isolates.csv` — isolate_id, species, source_dataset, collection_year
- `pairs.csv` — isolate_id, drug_id, label_bin (R=1, S=0)
- `genome_features.csv` — isolate_id + k-mer/AMR gene features (~2.5GB)
