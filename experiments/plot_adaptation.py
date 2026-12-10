"""Operator choices over the run: how ops-Q and ops-ALNS adapt during a run.

Reads the per-step trace (elapsed share of budget, action, outcome) saved in
``selector_stats["trace"]`` of every run JSON, splits the budget into time bins,
and plots the share of each destroy-and-repair pair per bin, averaged over
runs, for each selector (columns) and fleet class (rows).

Usage (after running the adaptation experiment, see README):
    python experiments/plot_adaptation.py --res results/adapt --out paper/figs
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mvrdc.analysis import load_runs  # noqa: E402  (unpacks runs.zip if needed)
from mvrdc.operators import OP_NAMES  # noqa: E402

LAB = {"ops-alns": "ops-ALNS", "ops-q": "ops-Q (ours)"}
CLS_LAB = {"A0": "A0: small vehicles", "A1/A2": "A1/A2: large vehicles"}


def load_trace(res_dir: str, n_bins: int) -> pd.DataFrame:
    """One row per (run, time bin, operator) with that operator's share of the bin's steps."""
    rows = []
    for r in load_runs(res_dir):
        tr = r.get("selector_stats", {}).get("trace")
        if not tr:
            continue  # run made before the trace was added
        t = np.array(tr, dtype=float)
        b = np.minimum((t[:, 0] * n_bins).astype(int), n_bins - 1)
        a = t[:, 1].astype(int)
        cls = "A0" if r["instance"].startswith("A0") else "A1/A2"
        for k in range(n_bins):
            m = b == k
            if not m.any():
                continue
            cnt = np.bincount(a[m], minlength=len(OP_NAMES))
            for h, c in enumerate(cnt):
                rows.append({"instance": r["instance"], "algorithm": r["algorithm"], "seed": r["seed"],
                             "cls": cls, "bin": k, "op": OP_NAMES[h], "share": c / m.sum()})
    if not rows:
        raise SystemExit(f"no runs with a trace in {res_dir}/runs")
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each operator in the first and last third of the budget, per selector and class."""
    n_bins = df["bin"].max() + 1
    df = df.assign(part=np.where(df["bin"] < n_bins / 3, "first third",
                                 np.where(df["bin"] >= 2 * n_bins / 3, "last third", "middle")))
    s = (df[df.part != "middle"].groupby(["algorithm", "cls", "part", "op"])["share"].mean()
         .unstack("part").round(3))
    s["change"] = (s["last third"] - s["first third"]).round(3)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results/adapt")
    ap.add_argument("--out", default="paper/figs")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    df = load_trace(args.res, args.bins)
    algs = [a for a in LAB if a in df.algorithm.unique()]
    classes = [c for c in CLS_LAB if c in df.cls.unique()]

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    # Removal operator -> colour family; greedy repair light, regret-2 dark.
    removals = list(dict.fromkeys(o.split("+")[0] for o in OP_NAMES))
    cmaps = [plt.get_cmap(c) for c in ("Blues", "Oranges", "Greens", "Purples", "Reds")]
    color = {o: cmaps[removals.index(o.split("+")[0]) % 5](0.45 if o.endswith("greedy") else 0.8)
             for o in OP_NAMES}

    fig, ax = plt.subplots(len(classes), len(algs), figsize=(7.16, 1.45 * len(classes) + 0.45),
                           sharex=True, sharey=True, squeeze=False)
    x = (np.arange(args.bins) + 0.5) / args.bins
    for i, c in enumerate(classes):
        for j, a in enumerate(algs):
            g = df[(df.cls == c) & (df.algorithm == a)]
            m = g.groupby(["bin", "op"])["share"].mean().unstack("op").reindex(
                index=range(args.bins), columns=list(OP_NAMES)).fillna(0)
            m = m.div(m.sum(axis=1).replace(0, 1), axis=0)
            n_runs = g.groupby(["instance", "seed"]).ngroups
            # extend the bin-centre values to the edges so the areas fill the axis
            xs = np.r_[0.0, x, 1.0]
            ys = np.vstack([m.values[:1], m.values, m.values[-1:]]).T
            ax[i, j].stackplot(xs, ys, colors=[color[o] for o in OP_NAMES], lw=0)
            ax[i, j].set_xlim(0, 1)
            ax[i, j].set_ylim(0, 1)
            ax[i, j].set_title(f"{LAB[a]}, {CLS_LAB[c]} ({n_runs} run{'s' if n_runs != 1 else ''})", fontsize=7, pad=2)
            if j == 0:
                ax[i, j].set_ylabel("share of steps")
            if i == len(classes) - 1:
                ax[i, j].set_xlabel("share of the time budget")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[o]) for o in OP_NAMES]
    fig.legend(handles, OP_NAMES, ncol=len(OP_NAMES) // 2, fontsize=6, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0))
    plt.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "fig_adaptation.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"), dpi=200)

    s = summary(df)
    s.to_csv(os.path.join(args.res, "adaptation_summary.csv"))
    with pd.option_context("display.max_rows", 100, "display.width", 120):
        print(s)
    print("figure written to", path)


if __name__ == "__main__":
    main()
