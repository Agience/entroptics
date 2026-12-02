"""Regenerate the golden contracts (tests/golden/optics.json, tests/golden/gluing.json).

optics.json pins the full ``Aperture(W).optics()`` dict plus the screen read for a couple of
fixed seeds; gluing.json pins the gluing read of the fixed layouts in tests/gluing_layouts.py.
Any unintended numeric drift is caught.  Regenerate only when a change to the reads is
intended and reviewed:

    python tests/golden/_generate.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src/ (tests live under src/tests)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/tests, for the fixed layouts
import entroptics.aperture as A   # noqa: E402
from entroptics.experimental import glue   # noqa: E402
from gluing_layouts import LAYOUTS, draw   # noqa: E402

GLUING_N, GLUING_SEED = 4096, 11


def build_W(seed, T=80, F=48, amp=0.6):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, F)) + amp * np.sin(np.linspace(0, 25, T))[:, None]


def main():
    out = {}
    for seed in (7, 3):
        ap = A.Aperture(build_W(seed))
        sc = ap.projection()
        out[str(seed)] = {
            "optics": ap.optics(),
            "screen": {
                "coherence": float(sc.coherence),
                "K_signal": int(sc.K_signal),
                "noise_floor": float(sc.noise_floor),
                "sigma_top": float(sc.sigma_top),
                "H_screen": float(sc.H_screen),
                "delta_T": float(sc.delta_T),
                "delta_F": float(sc.delta_F),
            },
        }
    path = Path(__file__).with_name("optics.json")
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"wrote {path} ({len(out)} seeds)")
    gl = {key: gluing_record(name, cx) for key, name, cx in gluing_cases()}
    path = Path(__file__).with_name("gluing.json")
    path.write_text(json.dumps(gl, indent=2, sort_keys=True))
    print(f"wrote {path} ({len(gl)} layouts)")


def gluing_cases():
    """``(key, layout, complex)``: every layout real, and the nested layout complex."""
    return [(name, name, False) for name in LAYOUTS] + [("nested_complex", "nested", True)]


def gluing_record(name, complex_):
    """The gluing read of one layout as plain JSON: counts, edges, every canonical correlation."""
    g = glue(draw(name, GLUING_SEED, GLUING_N, complex_=complex_), seed=GLUING_SEED)
    return {
        "K": list(g.K),
        "pairs": {f"{v}{w}": {"G": pg.G, "edge": pg.edge, "s": [float(x) for x in pg.s]}
                  for (v, w), pg in g.pairs.items()},
        "triple": {"".join(map(str, k)): list(c) for k, c in g.triple.items()},
    }


if __name__ == "__main__":
    main()
