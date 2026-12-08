"""Toy illustration on synthetic data. Entry point: python3 src/run_demo.py

Inspired by Guo et al., TaxoSAE: Rethinking Sparse Autoencoders through
Taxonomic Logic (arXiv:2610.31894).

Question asked of the toy: a parent (hypernym) unit is trained with the rule
"be active whenever one of your bound hyponyms is". When does it also light up
for leaves that were never bound? The sweep varies alpha, the share of a leaf's
signal that it has in common with its siblings, and k, the number of bound
leaves per parent.

The computation uses only the Python standard library. matplotlib is optional
(a built-in PNG writer is used when it is missing).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from toy import N_PARENTS, LEAVES_PER_PARENT, run_once  # noqa: E402
from plot import save_figure  # noqa: E402

ALPHAS = [round(0.1 * i, 1) for i in range(11)]
K_BOUND = [1, 2, 3]
SEEDS = [101, 102, 103, 104, 105]
METRICS = ("leaf", "consistency", "unseen_parent")


def sweep():
    """Average each metric over seeds for every (k, alpha) pair."""
    curves = {}
    for k in K_BOUND:
        curves[k] = {m: [] for m in METRICS}
        for alpha in ALPHAS:
            runs = [run_once(alpha, k, s) for s in SEEDS]
            for m in METRICS:
                curves[k][m].append(sum(r[m] for r in runs) / len(runs))
    return curves


def first_alpha_reaching(values, level):
    """Smallest alpha on the grid where a curve reaches `level`, or None."""
    for a, v in zip(ALPHAS, values):
        if v >= level:
            return a
    return None


def main():
    start = time.time()
    out_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(out_dir, exist_ok=True)

    curves = sweep()
    chance = 1.0 / N_PARENTS

    print("Toy two-level readout on synthetic data")
    print("%d parents x %d leaves, %d seeds, k = bound leaves per parent"
          % (N_PARENTS, LEAVES_PER_PARENT, len(SEEDS)))
    print("")
    print("%-6s | %-26s | %-26s" % ("alpha", "unseen leaf -> parent acc", "bound leaf -> leaf acc"))
    print("%-6s | %-8s%-8s%-10s | %-8s%-8s%-10s" % ("", "k=1", "k=2", "k=3", "k=1", "k=2", "k=3"))
    for i, a in enumerate(ALPHAS):
        u = [curves[k]["unseen_parent"][i] for k in K_BOUND]
        lf = [curves[k]["leaf"][i] for k in K_BOUND]
        print("%-6.1f | %-8.2f%-8.2f%-10.2f | %-8.2f%-8.2f%-10.2f" % tuple([a] + u + lf))
    print("")
    print("Random guess for parent readout: %.2f" % chance)
    for k in K_BOUND:
        a90 = first_alpha_reaching(curves[k]["unseen_parent"], 0.9)
        cons = curves[k]["consistency"]
        print("k=%d: first alpha with unseen parent acc >= 0.90: %s, consistency range %.2f to %.2f"
              % (k, "none" if a90 is None else "%.1f" % a90, min(cons), max(cons)))

    i0, i5, i9 = ALPHAS.index(0.0), ALPHAS.index(0.5), ALPHAS.index(0.9)
    c1, c2, c3 = curves[1], curves[2], curves[3]
    results = {
        "alpha_grid": "0.0 to 1.0 by 0.1",
        "n_seeds": len(SEEDS),
        "chance_parent": round(chance, 3),
        "k2_unseen_par_a0.0": round(c2["unseen_parent"][i0], 3),
        "k2_unseen_par_a0.5": round(c2["unseen_parent"][i5], 3),
        "k2_unseen_par_a0.9": round(c2["unseen_parent"][i9], 3),
        "k2_seen_leaf_a0.0": round(c2["leaf"][i0], 3),
        "k2_seen_leaf_a0.5": round(c2["leaf"][i5], 3),
        "k2_seen_leaf_a0.9": round(c2["leaf"][i9], 3),
        "k2_consist_a0.5": round(c2["consistency"][i5], 3),
        "k1_unseen_par_a0.5": round(c1["unseen_parent"][i5], 3),
        "k3_unseen_par_a0.5": round(c3["unseen_parent"][i5], 3),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    how = save_figure(os.path.join(out_dir, "figure.png"), ALPHAS, curves, chance)
    print("")
    print("Wrote results/results.json and results/figure.png (figure via %s)" % how)
    print("Elapsed: %.1f s" % (time.time() - start))


if __name__ == "__main__":
    main()
