"""Uji McNemar eksak dua sisi untuk pasangan model pada data uji."""
import csv
from math import comb
from pathlib import Path

PAIRS = [("E4", "E5"), ("E4", "E6"), ("E4", "E7"),
         ("E8", "E9"), ("E8", "E10"), ("E8", "E11"), ("E7", "E11")]

benar = {}
with open(Path(__file__).parent / "tables" / "test_predictions.csv", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        benar.setdefault(row["experiment"], {})[row["file"]] = row["actual"] == row["predicted"]


def mcnemar(b, c):
    return min(1.0, 2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))


assert mcnemar(0, 5) == 0.0625 and mcnemar(3, 3) == 1.0

print("Pasangan    Diperbaiki  Baru salah  p")
for a, b in PAIRS:
    assert benar[a].keys() == benar[b].keys(), "Citra uji kedua model harus sama"
    perbaikan = sum(benar[b][f] and not benar[a][f] for f in benar[a])
    baru = sum(benar[a][f] and not benar[b][f] for f in benar[a])
    print(f"{a + ' ke ' + b:<12}{perbaikan:>10}{baru:>12}  {mcnemar(perbaikan, baru):.2g}")
