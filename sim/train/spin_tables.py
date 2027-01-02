"""Measure the spin tables of many shapes and keep them as pickles (about 20 s per shape and core).

    xargs -P 4 -n 20 python train/spin_tables.py --dir /tmp/tables < shapes.txt
"""

import argparse
import os
import pickle

from rubiksnake.notation import parse_notation
from rubiksnake.spins import SpinTable


def load_table(notation, folder=None):
    f = os.path.join(folder, notation + ".pkl") if folder else None
    if f and os.path.exists(f):
        with open(f, "rb") as h:
            return pickle.load(h)
    t = SpinTable(parse_notation(notation))
    if f:
        with open(f + ".part", "wb") as h:
            pickle.dump(t, h)
        os.replace(f + ".part", f)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("shapes", nargs="+")
    a = ap.parse_args()
    for s in a.shapes:
        load_table(s, a.dir)
