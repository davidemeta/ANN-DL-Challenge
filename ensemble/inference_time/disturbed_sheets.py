"""Contact sheets for looking at class 0 (disturbed) by eye, from the team ensemble OOF (clean view).

Sheets (PNG, in results/sheets/):
  tp_disturbed            disturbed predicted as disturbed (what the model thinks disturbed is)
  fn_as_<class>           disturbed predicted as another class, one sheet per wrong class
  fp_from_<class>         other classes predicted as disturbed
  test_least_confident    test images with the lowest top probability (odd or corrupted images?)
Each tile: id, true label (T), prediction (P), p(disturbed), p(prediction).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
ENS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/team_oof/for_davide_OOF/1_E17_main_V4_E15_D"
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results/sheets"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["disturbed", "merging", "round", "in-between", "cigar", "barred", "tight", "loose", "edge-no-bulge", "edge-bulge"]
TILE, COLS, CAP = 192, 8, 30

oof = pd.read_csv(ENS / "oof.csv")
P = oof[[f"p{i}_clean" for i in range(10)]].values
oof["pred"], oof["p0"], oof["ppred"] = P.argmax(1), P[:, 0], P.max(1)


def sheet(df, folder, name, title, max_n=48):
    df = df.head(max_n)
    if df.empty:
        return 0
    rows = (len(df) + COLS - 1) // COLS
    img = Image.new("RGB", (COLS * TILE, rows * (TILE + CAP) + 34), "white")
    d = ImageDraw.Draw(img)
    d.text((8, 10), f"{title}  (n shown {len(df)})", fill="black")
    for k, r in enumerate(df.itertuples()):
        x, yy = (k % COLS) * TILE, 34 + (k // COLS) * (TILE + CAP)
        im = Image.open(DATA / folder / f"{r.id}.png").convert("RGB").resize((TILE - 4, TILE - 4))
        img.paste(im, (x + 2, yy))
        lab = f"T{r.label} " if hasattr(r, "label") and r.label >= 0 else ""
        d.text((x + 3, yy + TILE - 2), f"{r.id[-5:]} {lab}P{r.pred} p0={r.p0:.2f} pp={r.ppred:.2f}", fill="black")
    img.save(OUT / f"{name}.png")
    return len(df)


summary = []
d0 = oof[oof.label == 0]
summary.append(("tp_disturbed", sheet(d0[d0.pred == 0].sort_values("p0", ascending=False), "train", "tp_disturbed",
                                      "TRUE disturbed, predicted disturbed (most confident first)", 40), (d0.pred == 0).sum()))
for c, g in d0[d0.pred != 0].groupby("pred"):
    n = sheet(g.sort_values("ppred", ascending=False), "train", f"fn_as_{c}_{NAMES[c]}",
              f"TRUE disturbed, predicted {c} {NAMES[c]} (most confident mistake first)")
    summary.append((f"fn_as_{c}_{NAMES[c]}", n, len(g)))
fp = oof[(oof.label != 0) & (oof.pred == 0)]
for c, g in fp.groupby("label"):
    n = sheet(g.sort_values("p0", ascending=False), "train", f"fp_from_{c}_{NAMES[c]}",
              f"TRUE {c} {NAMES[c]}, predicted disturbed")
    summary.append((f"fp_from_{c}_{NAMES[c]}", n, len(g)))

# test images the ensemble is least sure about
PT = np.load(ENS / "test_probs.npy")
tid = pd.read_csv(ENS / "test_ids.csv")
tid = tid.rename(columns={tid.columns[0]: "id"})
t = pd.DataFrame(dict(id=tid.id.astype(str), pred=PT.argmax(1), p0=PT[:, 0], ppred=PT.max(1), label=-1))
summary.append(("test_least_confident", sheet(t.sort_values("ppred"), "test", "test_least_confident",
                                              "TEST, lowest top probability", 64), len(t)))

s = pd.DataFrame(summary, columns=["sheet", "shown", "total"])
s.to_csv(OUT / "index.csv", index=False)
print(s.to_string(index=False))
