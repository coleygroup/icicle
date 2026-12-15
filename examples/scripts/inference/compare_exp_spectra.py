"""Compare ICICLE-simulated EI spectra with experimental Agilent GC-MS runs.

Reads ChemStation ``data.ms`` files, extracts a background-subtracted spectrum
at the TIC apex, predicts the spectrum with ICICLE (full enumeration), and
writes a mirror-plot SVG/PNG per sample plus one interactive HTML showing the
chromatogram (with the extraction window) and per-peak fragment attributions.

Usage
-----
uv run examples/scripts/inference/compare_exp_spectra.py \
    --ckpt path/to/icicle_checkpoint.ckpt \
    --output-dir results/exp_data_comparison \
    --sample sampleA "CCCCCCC(C)=O" path/to/sampleA.d/data.ms \
    --sample sampleB "CCCCCC(=O)CC" path/to/sampleB.d/data.ms \
    --sample sampleB_late "CCCCCC(=O)CC" path/to/sampleB.d/data.ms 8.95-9.12

An optional 4th --sample value ``RTMIN-RTMAX`` (minutes) restricts where the TIC apex is searched,
e.g. to pick a second diastereomer peak instead of the largest peak.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import plotly
import plotly.graph_objects as go
import plotly.io as pio
import torch
from matplotlib.colors import to_hex
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.Draw import rdMolDraw2D

from icicle.analysis.metrics import cosine_similarity, entropy_similarity
from icicle.models.eims_predictor import EIMSPredictorFromFullEnumeration
from icicle.models.intensity_model import IntensityPredictor
from icicle.utils.visualization.mass_spectra import plot_mirrored_spectra
from icicle.utils.visualization.style import save_fig, set_style, spec_colors


def read_chemstation_ms(
    path: str,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Read an Agilent ChemStation MSD ``data.ms`` file.

    Returns
    -------
    tuple
        Retention times in minutes, and per-scan ``(mz, abundance)`` arrays.
    """
    b = Path(path).read_bytes()
    assert (
        b"GC / MS Data File" in b[:32]
    ), f"{path} is not a ChemStation MS file"
    n_scans = struct.unpack(">H", b[0x142:0x144])[0]
    pos = 2 * struct.unpack(">H", b[0x10A:0x10C])[0] - 2
    times, scans = [], []
    for _ in range(n_scans):
        length = 2 * struct.unpack(">H", b[pos : pos + 2])[0]
        times.append(struct.unpack(">I", b[pos + 2 : pos + 6])[0] / 60000)
        n_peaks = struct.unpack(">H", b[pos + 12 : pos + 14])[0]
        d = np.frombuffer(b[pos + 18 : pos + 18 + 4 * n_peaks], ">u2").reshape(
            -1, 2
        )
        # Abundance is packed as a 14-bit mantissa with a base-8 exponent.
        scans.append(
            (d[:, 0] / 20, (d[:, 1] & 0x3FFF) * 8.0 ** (d[:, 1] >> 14))
        )
        pos += length
    return np.array(times), scans


def extract_spectrum(
    times,
    scans,
    n_bins,
    apex_halfwidth=2,
    bg_window=(0.30, 0.20),
    rt_range=(3.0, np.inf),
):
    """Average scans around the TIC apex, subtract a pre-peak background, bin
    to nominal m/z."""
    binned = np.zeros((len(scans), n_bins))
    for i, (mz, ab) in enumerate(scans):
        idx = np.round(mz).astype(int)
        keep = idx < n_bins
        np.add.at(binned[i], idx[keep], ab[keep])
    tic = binned.sum(1)
    apex = int(
        np.argmax(
            np.where((times > rt_range[0]) & (times < rt_range[1]), tic, 0)
        )
    )
    t0 = times[apex]
    bg = (times > t0 - bg_window[0]) & (times < t0 - bg_window[1])
    spec = binned[apex - apex_halfwidth : apex + apex_halfwidth + 1].mean(
        0
    ) - binned[bg].mean(0)
    spec = np.clip(spec, 0, None)
    return spec / spec.max(), tic, apex, bg


def predict_with_attributions(model, smiles):
    """Predict a spectrum and per-(fragment, H-shift) monoisotopic
    contributions per m/z bin."""
    ip = model.intensity_predictor
    caught = {}
    hooks = [
        ip.output_map.register_forward_hook(
            lambda m, i, o: caught.__setitem__("out", o)
        ),
        ip.isomer_attn_out.register_forward_hook(
            lambda m, i, o: caught.__setitem__("attn", o)
        ),
    ]
    result = model.predict_from_smiles(smiles)
    for h in hooks:
        h.remove()
    engine = model._generate_fragments(
        smiles, "cpu"
    )  # same deterministic enumeration, for drawing
    entries = list(engine.frag_to_entry.values())
    # Mirrors IntensityPredictor.forward: relu(output) * softmax(attention over all frags x shifts).
    contrib = (
        torch.relu(caught["out"][0])
        * torch.softmax(caught["attn"][0].flatten(), 0).view_as(
            caught["out"][0]
        )
    ).numpy()
    assert contrib.shape[0] == len(entries), "fragment order mismatch"
    shifts = np.arange(-ip.h_shift_range, ip.h_shift_range + 1)
    buckets = ip.inten_buckets.cpu().numpy()

    per_bin = {}
    for i, e in enumerate(entries):
        bins = np.clip(
            np.searchsorted(buckets, e.base_mass + shifts), 0, ip.mass_bins - 1
        )
        for b, h, c in zip(bins, shifts, contrib[i]):
            if c > 0:
                per_bin.setdefault(int(b), []).append((i, int(h), float(c)))

    frags = []
    for e in entries:
        d = engine.get_draw_dict(e.frag)
        drawer = rdMolDraw2D.MolDraw2DSVG(300, 220)
        yellow = (1.0, 0.85, 0.1)
        drawer.DrawMolecule(
            d.mol,
            highlightAtoms=list(d.hatoms),
            highlightBonds=list(d.hbonds),
            highlightAtomColors={a: yellow for a in d.hatoms},
            highlightBondColors={b: yellow for b in d.hbonds},
        )
        drawer.FinishDrawing()
        frags.append(
            {
                "form": e.form,
                "mass": round(float(e.base_mass), 3),
                "depth": e.tree_depth,
                "svg": drawer.GetDrawingText(),
            }
        )

    peaks = {}
    for b, items in per_bin.items():
        total = sum(c for _, _, c in items)
        items.sort(key=lambda x: -x[2])
        peaks[b] = [
            {"f": i, "h": h, "share": round(c / total, 3)}
            for i, h, c in items
            if c / total >= 0.01
        ]
    spec = result["intensities"] / result["intensities"].max()

    # Self-check: monoisotopic attributions should explain the predicted spectrum (isotopes aside).
    mono = np.zeros_like(spec)
    for b, items in per_bin.items():
        mono[b] = sum(c for _, _, c in items)
    assert (
        cosine_similarity(mono, spec) > 0.9
    ), "attributions do not match predicted spectrum"
    return spec, frags, peaks


def sample_html(
    label, smiles, times, tic, apex, exp, sim, frags, peaks, scores
):
    """Build the HTML section for one sample (chromatogram + mirror plot +
    fragment panel)."""
    chrom = go.Figure(
        go.Scatter(
            x=times,
            y=tic,
            mode="lines",
            line=dict(color="#444", width=1),
            name="TIC",
            hovertemplate="RT %{x:.3f} min<br>TIC %{y:.3g}<extra></extra>",
        )
    )
    chrom.add_vline(
        x=times[apex],
        line=dict(color="#E69F00", dash="dash", width=2),
        annotation_text=f"spectrum @ {times[apex]:.3f} min",
        annotation_position="top right",
    )
    chrom.update_layout(
        height=280,
        margin=dict(l=60, r=20, t=30, b=40),
        xaxis=dict(
            title="Retention time (min)",
            range=[times[apex] - 1, times[apex] + 1],
        ),
        yaxis_title="TIC",
        template="simple_white",
        showlegend=False,
    )

    mz = np.arange(len(sim))
    s, e = sim > 0.005, exp > 0.005
    custom = [json.dumps(peaks.get(int(m), [])) for m in mz[s]]
    mirror = go.Figure(
        [
            go.Bar(
                x=mz[s],
                y=sim[s],
                width=0.6,
                marker_color=to_hex(spec_colors["pred_spec"]),
                name="ICICLE (simulated)",
                customdata=custom,
                hovertemplate="m/z %{x}<br>rel. int. %{y:.3f}<extra>simulated</extra>",
            ),
            go.Bar(
                x=mz[e],
                y=-exp[e],
                width=0.6,
                marker_color=to_hex(spec_colors["true_spec"]),
                name="Experimental",
                hovertemplate="m/z %{x}<br>rel. int. %{customdata:.3f}<extra>experimental</extra>",
                customdata=exp[e],
            ),
        ]
    )
    mirror.update_layout(
        height=420,
        barmode="overlay",
        template="simple_white",
        margin=dict(l=60, r=20, t=30, b=40),
        xaxis=dict(title="m/z", range=[0, max(mz[s | e].max(), 0) + 10]),
        yaxis=dict(title="Relative intensity", range=[-1.1, 1.1]),
        legend=dict(x=0.99, xanchor="right", y=0.99),
    )
    div = f"mirror_{label}"
    return f"""
<section><h2>{label} <code>{smiles}</code></h2>
<p>cosine = {scores['cos']:.3f} &middot; entropy similarity = {scores['ent']:.3f}</p>
{pio.to_html(chrom, full_html=False, include_plotlyjs=False)}
<div class="row"><div class="plot">{pio.to_html(mirror, full_html=False, include_plotlyjs=False, div_id=div)}</div>
<div class="panel" id="panel_{label}"><em>Hover a simulated (upper) peak to inspect its fragments (highlighted in yellow).</em></div></div>
<script>attach("{div}", "panel_{label}", {json.dumps(frags)});</script>
</section>"""


HTML_HEAD = """<!doctype html><html><head><meta charset="utf-8"><title>ICICLE vs experimental</title>
<style>body{font-family:sans-serif;max-width:1300px;margin:auto;padding:0 16px;background:#fff;color:#222}
.row{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:16px}.plot{min-width:0}.panel{max-height:420px;overflow:auto;font-size:13px;border:1px solid #ddd;border-radius:6px;padding:8px}@media(max-width:800px){.row{grid-template-columns:1fr}}
.frag{border-bottom:1px solid #ddd;padding:4px 0}section{margin-bottom:48px}</style>
<script>{plotly}</script><script>
function attach(divId, panelId, frags){
  const el=document.getElementById(divId), panel=document.getElementById(panelId);
  el.on('plotly_hover', ev=>{
    const p=ev.points[0]; if(p.curveNumber!==0) return;
    const items=JSON.parse(p.customdata);
    if(!items.length){panel.innerHTML=`<b>m/z ${p.x}</b><br>No monoisotopic fragment (isotope peak).`;return;}
    panel.innerHTML=`<b>m/z ${p.x}</b> (rel. int. ${p.y.toFixed(3)})`+items.map(it=>{const f=frags[it.f];
      const hs=it.h===0?'':(it.h>0?` +${it.h}H`:` ${it.h}H`);
      return `<div class="frag">${f.svg}<br><b>${f.form}${hs}</b> &middot; ${(100*it.share).toFixed(1)}% of peak<br>base mass ${f.mass}, depth ${f.depth}</div>`}).join('');
  });
}
</script></head><body>"""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output-dir", default="results/exp_data_comparison")
    parser.add_argument(
        "--sample",
        nargs="+",
        action="append",
        required=True,
        help="LABEL SMILES DATA_MS [RTMIN-RTMAX]; repeat per sample",
    )
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ip = IntensityPredictor.load_from_checkpoint(args.ckpt, map_location="cpu")
    model = EIMSPredictorFromFullEnumeration(
        min_mz=ip.min_mz,
        max_mz=ip.max_mz,
        bin_width=ip.bin_width,
        intensity_predictor=ip,
    ).eval()
    set_style("manuscript")

    sections = []
    for sample in args.sample:
        assert len(sample) in (
            3,
            4,
        ), f"--sample needs LABEL SMILES DATA_MS [RTMIN-RTMAX], got {sample}"
        label, smiles, path = sample[:3]
        rt_range = (
            tuple(map(float, sample[3].split("-")))
            if len(sample) == 4
            else (3.0, np.inf)
        )
        times, scans = read_chemstation_ms(path)
        sim, frags, peaks = predict_with_attributions(model, smiles)
        exp, tic, apex, bg = extract_spectrum(
            times, scans, len(sim), rt_range=rt_range
        )
        scores = {
            "cos": cosine_similarity(sim, exp),
            "ent": entropy_similarity(sim, exp),
        }
        print(
            f"{label}: apex RT {times[apex]:.3f} min, cosine {scores['cos']:.3f}, entropy {scores['ent']:.3f}"
        )

        fig = plot_mirrored_spectra(
            true_spec=exp,
            pred_spec=sim,
            title=f"{label} (cos {scores['cos']:.2f})",
            predicted_label="ICICLE",
            true_label="Experimental",
        )
        ax = fig.axes[0]
        ax.set_xlim(
            0, ExactMolWt(MolFromSmiles(smiles)) + 10
        )  # same range as with the structure inset
        ax.set_yticks(
            [-1, -0.5, 0, 0.5, 1], ["1.0", "0.5", "0.0", "0.5", "1.0"]
        )
        save_fig(fig, f"mirror_{label}", out)
        sections.append(
            sample_html(
                label, smiles, times, tic, apex, exp, sim, frags, peaks, scores
            )
        )

    plotly_js = (
        plotly.offline.get_plotlyjs()
    )  # inlined so the HTML works offline
    (out / "mirror_interactive.html").write_text(
        HTML_HEAD.replace("{plotly}", plotly_js)
        + "".join(sections)
        + "</body></html>"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
