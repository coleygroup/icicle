"""Peak fragment bitmasks must index atoms of ``atlas_smiles`` (ATLAS FRAGS convention)."""

import os

import numpy as np
import pytest
import torch
from rdkit import Chem

from icicle.models.eims_predictor import EIMSPredictorFromFullEnumeration
from icicle.models.intensity_model import IntensityPredictor

CKPT = os.environ.get(
    "ICICLE_CKPT",
    "checkpoints/entropy_random_s1/checkpoints/best-model-val_loss=0.1183-epoch=48.ckpt",
)
SMILES = [
    "CC(=O)Nc1ccc(O)cc1",
    "OC(=O)C1=CC=CC=C1C(O)=O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CCCCCCCCCCCCCCCC(=O)OC",
    "ClC1=CC=C(C=C1)C(C1=CC=C(Cl)C=C1)C(Cl)(Cl)Cl",
]


@pytest.mark.skipif(not os.path.exists(CKPT), reason="checkpoint not available")
def test_peak_frags_match_atlas_smiles():
    ip = IntensityPredictor.load_from_checkpoint(CKPT, map_location="cpu")
    model = EIMSPredictorFromFullEnumeration(
        min_mz=ip.min_mz, max_mz=ip.max_mz, bin_width=ip.bin_width, intensity_predictor=ip
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    results = [
        r
        for batch in model.stream_predict_from_smiles(
            SMILES, device=device, batch_size=len(SMILES), max_nodes=100, peak_frags=True
        )
        for r in batch
    ]
    n_attributed = n_peaks = 0
    for res in results:
        mol = Chem.MolFromSmiles(res["atlas_smiles"])
        n_bytes = -(-mol.GetNumAtoms() // 8)
        peaks = np.nonzero(np.asarray(res["intensities"]) > 0)[0]
        masks = res["peak_frags"].reshape(-1, n_bytes)
        assert len(masks) == len(peaks)
        for mz, m in zip(peaks, masks):
            frag = int.from_bytes(m.tobytes(), "little")
            n_peaks += 1
            if frag == 0:
                continue
            n_attributed += 1
            atoms = [i for i in range(mol.GetNumAtoms()) if frag >> i & 1]
            sub = Chem.RWMol(mol)
            for i in sorted(set(range(mol.GetNumAtoms())) - set(atoms), reverse=True):
                sub.RemoveAtom(i)
            assert len(Chem.GetMolFrags(sub)) == 1, (res["atlas_smiles"], atoms)
            pt = Chem.GetPeriodicTable()
            heavy = sum(pt.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(i).GetSymbol()) for i in atoms)
            hs = sum(mol.GetAtomWithIdx(i).GetTotalNumHs() for i in atoms)
            # ICICLE peaks: fragment +/- 6 H shifts, + up to 3 isotope bins
            assert heavy + (hs - 6) * 1.008 - 1 <= mz <= heavy + (hs + 6) * 1.008 + 4, (
                res["atlas_smiles"], mz, atoms
            )
    assert n_attributed / n_peaks > 0.95, (n_attributed, n_peaks)
