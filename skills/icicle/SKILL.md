---
name: icicle
description: Simulate electron-ionization (EI, GC-MS) mass spectra from SMILES with ICICLE, attribute peaks to fragments, compare against experimental spectra, rank candidate structures, and run library-scale inference, training or paper evaluations. Use when predicting EI-MS spectra, scoring candidate structures against a measured GC-MS spectrum, or working in the ICICLE repo.
---

# ICICLE

ICICLE predicts a nominal-mass EI spectrum for a SMILES. It enumerates fragments (MAGMa-style bond breaking), then an Intensity Predictor scores each fragment and H-shift. Every predicted peak traces back to a fragment substructure.

## Setup
- Install: `uv sync --extra cu124` (or `--extra cpu`), then `uv pip install -e .`. Run everything with `uv run`.
- Weights: gated at https://huggingface.co/CRG-MIT/ICICLE (needs a NIST 23 license). You need an Intensity Predictor `.ckpt`. A Fragment Generator `.ckpt` is optional: without it, full enumeration is used, which is the recommended path. If no checkpoint path is known, ask the user for one rather than guessing.
- Only set up WandB (`WANDB_PROJECT`, `WANDB_ENTITY`) if you are training or running evaluations.
- If you see the `lazyInitCUDA is deprecated` warning, it is harmless. Silence it with `export TORCH_CPP_LOG_LEVEL=ERROR`.

## Pick the entry point
| Task | Use |
|---|---|
| A few to a few thousand SMILES → CSV/HDF5 (+ PNG plots) | `uv run src/icicle/main.py --intensity-predictor IP.ckpt --smiles "CCO" ... [--smiles-file f.csv] [--plot --top-fragments-to-plot 5] --output-format csv --output-folder out/` |
| Millions of SMILES, multi-GPU, resumable | `uv run src/icicle/batch_infer.py --intensity-predictor IP.ckpt --input x.csv --smiles-col smiles --output preds.hdf5 --num-gpus N` (HDF5 holds `smiles`, `intensities` (N×bins), `num_fragments`, `valid`) |
| Experimental Agilent `.d/data.ms` vs. predicted mirror plots, plus an interactive per-peak fragment HTML | `uv run examples/scripts/inference/compare_exp_spectra.py --ckpt IP.ckpt --output-dir out/ --sample LABEL SMILES path/data.ms [RTMIN-RTMAX]` |
| Ranking candidate structures against your own spectrum (any instrument, 2-column m/z–intensity) | `examples/notebooks/demo/experimental_spectrum_comparison.ipynb`, or the Python API below |
| Anything custom | Python API below |

`--help` on every script is accurate. Trust it over this file if the two disagree.

## Python API
```python
from icicle.models.eims_predictor import EIMSPredictorFromFullEnumeration
from icicle.analysis.metrics import cosine_similarity, entropy_similarity

model = EIMSPredictorFromFullEnumeration(
    min_mz=None, max_mz=None, bin_width=None,  # inferred from the checkpoint
    intensity_predictor_checkpoint="IP.ckpt",
).eval()
r = model.predict_from_smiles("CCO", device="cuda:0")  # or "cpu"
r["mz_bins"], r["intensities"]  # 1-D arrays, same length
r["fragments"]   # {base_mass: {"form", "structure" (RDKit mol), "highlights": {"atoms","bonds"}, "frag_hash"}}
r["dag_nodes"]   # fragment DAG: tree_depth, parent_hashes, ...
```
- Many SMILES on GPU: `model.predict_from_smiles_parallel(smiles_list, device="cuda:0", batch_size=64)` returns a list of the same dicts.
- With a Fragment Generator: `EIMSPredictorWithFragmentGenerator(fragment_generator_checkpoint=..., intensity_predictor_checkpoint=...)`. It accepts the extra kwargs `max_nodes` and `threshold`.
- Invalid or unprocessable SMILES (for example salts with `.`) do not raise. They return all-zero intensities and `smiles == ""`, so check for that.
- Comparing to an experimental spectrum: bin it onto `r["mz_bins"]` (round m/z to the nearest integer and sum abundances per bin), normalize to max = 1, then call `cosine_similarity(pred, exp)` and `entropy_similarity(pred, exp)`. `compare_exp_spectra.py` has `read_chemstation_ms`, `extract_spectrum` (apex plus background subtraction) and `predict_with_attributions` (per-peak fragment shares) ready to import or copy.
- Plots: `icicle.utils.visualization.mass_spectra.plot_mass_spectrum(mz_bins, intensities, smiles=..., fragments=r["fragments"], max_fragments=5, output_path=...)` and `plot_mirrored_spectra(true_spec=..., pred_spec=...)`.

## Training and evaluation (Hydra configs live in `examples/configs/`)
- Train: `uv run src/icicle/train.py data=NIST data.split_name=scaffold_no_xeno_aas_deduplicated model=intensity_predictor` (or `model=fragment_generator`). For a smoke test, add `data.training_data_fraction=0.01`.
- Evaluate: `uv run src/icicle/eval.py data=NIST data.split_name=... eval=icicle_fe eval.similarity.enable=true`, or set `eval.retrieval_with_formula.enable=true`. Results go to `results/eval/<run>/`.
- Training and evaluation need the processed NIST 23 data under `data/NIST2023_GCMS_main/`. Do not try to create it. If it is missing, tell the user.
- Baselines, PubChem retrieval and paper reruns are documented in `README.md` and `baselines/README.md`. Read the relevant section there before running any of them.

## Gotchas
- EI only (70 eV, GC-MS, nominal mass). Not for ESI/LC-MS/MS: no adducts or precursor types. Use another model for those.
- The model was trained on NIST 23 small molecules. Expect weaker predictions on large, exotic or charged molecules.
- Higher cosine similarity means a better match. For candidate ranking, report both cosine and entropy similarity.
