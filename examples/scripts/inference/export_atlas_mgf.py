"""Export ICICLE batch predictions to the ICEBERG-atlas MGF layout (iceberg-atlas-webui).

Reads HDF5 files written by ``batch_infer.py --save-peak-frags`` (shard part files
``_shard_N.hdf5.part*.h5`` or a merged file) and appends one MGF entry per molecule to
``<out-dir>/<ms_pred.common.get_formula_subdir(formula)>/<formula>.mgf``, with the
same fields as ms-pred's ``run_scripts/iceberg_atlas/03_parse_into_mgf.py``:
``FRAGS`` holds, per peak, the dominant fragment's atom bitmask over
``SMILES`` (decode with ``ms_pred.magma.fragmentation.FragmentEngine(SMILES,
mol_str_canonicalized=True)``). Peaks are ICICLE's nominal-mass bins at 70 eV EI.

Runs in the ms-pred environment (needs ``ms_pred`` for formula/MGF helpers):

    cd ~/ms-pred && VIRTUAL_ENV= uv run --no-sync python \\
        ~/icicle-dev/examples/scripts/inference/export_atlas_mgf.py \\
        --inputs ~/icicle-dev/results/inference/atlas/_shard_*.hdf5.part*.h5 \\
        --out-dir /path/to/atlas/ei_out_mgf

Chunks already written are recorded in ``<out-dir>/written_chunks.txt`` and skipped
on rerun. A crash during a chunk's write can leave that chunk partly appended.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from ms_pred import common
from rdkit import Chem, RDLogger

ADDUCT = "[M]+"


def read_chunk(task):
    """Build ``{formula: mgf_text}`` for rows ``[lo, hi)`` of one HDF5 file."""
    path, lo, hi, min_rel, min_mz, bin_width = task
    RDLogger.DisableLog("rdApp.*")
    with h5py.File(path, "r") as f:
        inten = f["intensities"][lo:hi]
        smiles = f["atlas_smiles"].asstr()[lo:hi]
        frags = f["peak_frags"][lo:hi]
        valid = f["valid"][lo:hi]
    out = {}
    for spec, smi, pf, ok in zip(inten, smiles, frags, valid):
        mol = Chem.MolFromSmiles(smi) if ok and smi else None
        if mol is None or spec.max() <= 0:
            continue
        bins = np.nonzero(spec > 0)[0]
        masks = pf.reshape(len(bins), -1)
        keep = spec[bins] >= min_rel * spec.max()
        bins, masks = bins[keep], masks[keep]
        form = common.uncharged_formula(mol, mol_type="mol")
        meta = {
            "CHARGE": "1+",
            "PEPMASS": common.formula_mass(form) + common.ion2mass[ADDUCT],
            "DESCRIPTION": "ICICLE prediction",
            "FORMULA": form,
            "SMILES": smi,
            "INCHIKEY": Chem.MolToInchiKey(mol),
            "ADDUCT": ADDUCT,
            "COLLISION_ENERGY": 70,
            "FRAGS": ",".join(str(int.from_bytes(m.tobytes(), "little")) for m in masks),
        }
        peaks = np.stack([min_mz + bins * bin_width, spec[bins] / spec.max()], axis=1)
        out.setdefault(form, []).append((meta, peaks))
    return task[:3], {
        form: common.build_mgf_str(entries, sort_peaks=False) for form, entries in out.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Prediction HDF5 files.")
    parser.add_argument("--out-dir", required=True, help="Atlas adduct directory to write.")
    parser.add_argument("--min-rel-intensity", type=float, default=1e-3, help="Drop peaks below this fraction of the base peak.")
    parser.add_argument("--min-mz", type=float, default=0.0)
    parser.add_argument("--bin-width", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--max-cpu", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "written_chunks.txt"
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()

    tasks = []
    for path in map(str, args.inputs):
        with h5py.File(path, "r") as f:
            n = f["intensities"].shape[0]
        for lo in range(0, n, args.chunk_size):
            hi = min(lo + args.chunk_size, n)
            if f"{path}:{lo}:{hi}" not in done:
                tasks.append((path, lo, hi, args.min_rel_intensity, args.min_mz, args.bin_width))
    print(f"{len(tasks)} chunks to write ({len(done)} already done)")
    if not tasks:
        return

    def write(results):
        for (path, lo, hi), form_mgf in results:
            for form, mgf_text in form_mgf.items():
                mgf = out_dir / common.get_formula_subdir(form) / f"{form}.mgf"
                mgf.parent.mkdir(parents=True, exist_ok=True)
                with open(mgf, "a") as fh:
                    fh.write(mgf_text)
                    fh.write("\n\n")
            with open(done_path, "a") as fh:
                fh.write(f"{path}:{lo}:{hi}\n")

    common.chunked_parallel(
        tasks, read_chunk, output_func=write, chunks=len(tasks), max_cpu=args.max_cpu
    )


if __name__ == "__main__":
    main()
