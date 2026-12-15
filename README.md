# AMR-OOD --- code and data

Code, data, and appendices for *When Time Hides Structure: Temporal Novelty
Decomposition with AMR-OOD* (Seongbin Park, Jaeyeol Lim, Kyeonghun Kim,
Hyuk-Jae Lee, Nam-Joon Kim), AAAI-27 Special Track on AI for Social Impact.  It contains the supplement itself, the
harmonized corpus, the split definitions, and every piece of code needed to
rebuild the corpus, run the experiment grid, and emit each number and figure
the paper reports.

**Project page:** <https://imsilab.github.io/amr-ood/>

This is the IMSI Lab copy of the AAAI-27 release.  The original repository is
<https://github.com/sbpark325/amr-ood>, and the data archive is attached to its
v1.0 release (see *Getting the data* below).

## Layout

```
supplement.pdf               the supplement (Appendices A-J); the appendix
                             letters referenced below are its sections
data/merged_v6/raw/          the four harmonized tables (Appendix B)
  drugs.csv                  131 antibiotics with SMILES
  isolates.csv               315,103 isolates with species and collection year
  pairs.csv                  3,016,793 isolate-drug measurements, binarized
data/merged_v6/processed/
  genome_features_processed.csv
                             the 504-gene AMR block, 0/1 per isolate
data/merged_v6/splits/
  local_edit_pairs.csv       E_edit edge list, one graph per source group;
                             `edit_size` is e(a,b), and `scaffold_id` is the
                             shared scaffold for a scaffold-derived edge or
                             `tanimoto_sim` for a fingerprint-derived one
  scaffolds.csv              Bemis-Murcko scaffold per drug
src/amrood/                  the package: splits, chemistry, models, objectives,
                             training, evaluation, analysis
scripts/data/{download,enrich,build}/
                             corpus rebuild pipeline (stage 1 below)
scripts/run_experiment.py    prepare_data / build_splits, used by stage 1
scripts/run_robustness_experiments.py   the grid runner (stage 2)
scripts/export_cells_csv.py           merge to cells.csv / per_seed.csv (stage 3)
scripts/paper_numbers.py                every quoted quantity (stage 4)
scripts/make_clean_figs.py              main-paper figures
scripts/make_supp_figs.py               supplementary figures
scripts/model_free_baseline.py          the fitted-nothing reference (CPU only)
configs/                     default data, split, model, training, eval settings
tests/                       unit tests for splits, metrics, and importers
```

Splits ship as definitions rather than as index dumps: the grid runner rebuilds
them under seed 42, which fixes every shuffle and fold assignment.  One step is
not settled by the seed -- whether an edit candidate resolves inside the
two-second `FindMCS` budget depends on the machine -- so `E_edit` can differ
slightly between rebuilds, which is why the edge list is shipped.  The other
splits use no such budget and a rebuild reproduces them exactly.

## Getting the data

The three largest tables (`raw/pairs.csv`, `raw/isolates.csv`, and
`processed/genome_features_processed.csv`, about 0.9 GB together) exceed
GitHub's file-size limit, so they are attached to the
[v1.0 release](https://github.com/sbpark325/amr-ood/releases/tag/v1.0) as
`amr-ood-data-merged_v6.zip`.  Unzip it at the repository root; it restores
`data/merged_v6/` in the layout above.  The small tables (`drugs.csv` and the
split definitions) are in the repository itself.

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.9
pip install -e ".[graph]"
```

Minimum versions the pipeline requires: PyTorch >= 2.0, PyTorch Geometric
>= 2.4, RDKit >= 2023.3, scikit-learn >= 1.3, NumPy >= 1.24, pandas >= 2.0,
SciPy >= 1.10, Optuna >= 3.0.

## Reproduction order

The tables under `data/merged_v6/` are the fixed input to everything below, so
stage 1 can be skipped; it is included so the snapshot can be refreshed
against a later state of the three living source databases.

1. Harmonize (optional, and it re-downloads). `scripts/data/download/`
   retrieves each of the nine collections, `scripts/data/enrich/` attaches
   collection years, AMR-gene annotations, and drug structures, and
   `scripts/data/build/build_merged_v6.py` normalizes, deduplicates, and
   consolidates them into the tables under `raw/`, then calls `prepare_data`
   (in `scripts/run_experiment.py`) to write `processed/`.  Running this against
   the live repositories yields a later snapshot than the one shipped here,
   which was retrieved between 18 and 25 March 2026.

2. Run the grid.

   ```bash
   python scripts/run_robustness_experiments.py --data-dir data/merged_v6/raw
   ```

   Note that the runner's default grid is wider than the reported one: it
   also enumerates three objectives (`alc`, `alc_la`, `recency`) that the paper
   does not report.  The reported grid is the other fourteen -- ERM plus the
   thirteen alternatives of the paper's objective table -- over seven encoders,
   i.e. 98 encoder-objective pairs and 8,166 cells.  To run exactly those,
   restrict with `--loss` (one objective per invocation):

   ```bash
   for L in erm class_balanced focal group_dro irm vrex coral             graph_laplacian lipschitz edit_aware edit_effect             spectral_decoupling drug_mixup contrastive_drug; do
     python scripts/run_robustness_experiments.py             --data-dir data/merged_v6/raw --loss "$L"
   done
   ```

   `--goal A` restricts to the temporal axis and `--goal B` to the structural
   one; `--source`, `--model`, `--cutoff`, and `--split` narrow further, and
   `--dry-run` enumerates without training.  The runner refuses to start with
   less than 5 GB free on the results filesystem (`--min-free-gb`).

   Genotype-enabled cells read
   `data/merged_v6/processed/genome_features_processed.csv`; everything else
   comes from `raw/`.
   Every split is constructed in memory under seed 42 -- drug and scaffold
   assignments, local-edit edges, temporal cutoffs, and the volume-matched
   random references -- and the source x genotype x encoder x objective cells
   are trained under seeds 42, 123, 456.  Each cell writes a `results.json`
   recording fold sizes, selected hyperparameters, validation score, per-seed
   test metrics, subgroup scores and supports, and its own wall-clock time.
   `--hp-trials 20` reproduces the Optuna TPE search behind the settings listed
   in the appendix.  Without it each cell runs on the default configuration, so
   pass it (or place a `results/robustness/tuned_hp.json` mapping
   `"<model>__<loss>"` to a hyperparameter dict) to reproduce the reported
   numbers rather than an untuned grid.

3. Merge.

   ```bash
   python scripts/export_cells_csv.py
   ```

   Cell-level files are collected into one table for the temporal splits with
   their matched random references and one for the structural splits, and
   flattened into `cells.csv` (one row per cell) and `per_seed.csv` (one row per
   cell and seed).

4. Analyze.

   ```bash
   python scripts/paper_numbers.py
   python scripts/make_clean_figs.py
   python scripts/make_supp_figs.py
   python scripts/model_free_baseline.py     # CPU, reads the tables directly
   ```

   `paper_numbers.py` emits every quantity quoted in the main paper and in the
   supplement; the figure scripts draw from the same pass, so text, tables, and
   figures come from one traversal of one merge.

## Cost

The reported grid is 8,166 cells and about 1,160 GPU-hours.  Each cell trains on
a single GPU (A100 80GB, A6000 48GB, or L40S 48GB); no cell is model- or
data-parallel, so any one of them reproduces any cell.  Nothing in the pipeline
needs more host memory than a single source table: the largest, ARMD, holds
1.55M pairs.

## Licences

The corpus and the splits are released under CC BY 4.0 (`data/LICENSE-DATA.md`,
which also lists the upstream collections and their terms); all code is under
the MIT licence (`LICENSE`).

## Citation

```bibtex
@inproceedings{park2027amrood,
  title     = {When Time Hides Structure: Temporal Novelty Decomposition with AMR-OOD},
  author    = {Park, Seongbin and Lim, Jaeyeol and Kim, Kyeonghun and Lee, Hyuk-Jae and Kim, Nam-Joon},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
