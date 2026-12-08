"""Toy illustration on synthetic data: a two-level concept readout with an is-a target rule.

Inspired by Guo et al., TaxoSAE: Rethinking Sparse Autoencoders through
Taxonomic Logic (arXiv:2610.31894). This file is not their model. It is a tiny
closed-form stand-in written for this demo with the Python standard library.

Synthetic world (every number here is this toy's own choice):
  * 4 parent concepts, each with 4 leaf concepts (16 leaves).
  * Every concept gets its own orthonormal direction in a 24-dim space.
  * A leaf's representation is sqrt(alpha) * parent_dir + sqrt(1 - alpha) * leaf_dir
    plus Gaussian noise. alpha is the share of a leaf's signal that it has in
    common with its siblings.
  * Only the first k leaves of each parent are bound (supervised). The other
    leaves are unseen and appear only at test time.

Readout stack (also the toy's own choice):
  * Level 1: one ReLU unit per bound leaf (ridge-fit linear encoder) and a
    ridge-fit linear decoder that reconstructs the representation.
  * Level 2: one ReLU unit per parent. It reads only the level-1
    reconstruction. Its training target follows the is-a rule: a parent is on
    whenever one of its bound hyponyms is on.
"""
import math
import random

N_PARENTS = 4
LEAVES_PER_PARENT = 4
DIM = 24
NOISE = 0.2          # per-dimension noise std
N_TRAIN = 20         # training samples per bound leaf
N_TEST = 20          # test samples per leaf
RIDGE_ENC = 0.5      # ridge strength for the two encoders
RIDGE_DEC = 0.1      # ridge strength for the level-1 decoder


def orthonormal_directions(rng, count, dim):
    """Gram-Schmidt on Gaussian vectors. Returns `count` orthonormal vectors in R^dim."""
    basis = []
    while len(basis) < count:
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for b in basis:
            dot = sum(x * y for x, y in zip(v, b))
            v = [x - dot * y for x, y in zip(v, b)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 1e-8:
            basis.append([x / norm for x in v])
    return basis


def make_world(rng, alpha):
    """Leaf centers that mix a shared parent direction and a private leaf direction."""
    n_leaves = N_PARENTS * LEAVES_PER_PARENT
    dirs = orthonormal_directions(rng, N_PARENTS + n_leaves, DIM)
    a, b = math.sqrt(alpha), math.sqrt(max(0.0, 1.0 - alpha))
    centers, parent_of = [], []
    for leaf in range(n_leaves):
        p = leaf // LEAVES_PER_PARENT
        u, v = dirs[p], dirs[N_PARENTS + leaf]
        centers.append([a * x + b * y for x, y in zip(u, v)])
        parent_of.append(p)
    return centers, parent_of


def sample(rng, center, n):
    """n noisy copies of one leaf center."""
    return [[c + rng.gauss(0.0, NOISE) for c in center] for _ in range(n)]


def solve(G, B):
    """Solve G W = B by Gauss-Jordan elimination with partial pivoting."""
    n = len(G)
    M = [G[i][:] + B[i][:] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        row = [x / pv for x in M[c]]
        M[c] = row
        for r in range(n):
            if r != c:
                f = M[r][c]
                if f != 0.0:
                    M[r] = [x - f * y for x, y in zip(M[r], row)]
    return [M[i][n:] for i in range(n)]


def ridge_fit(X, T, lam):
    """Weights W ((d+1) x k, last row is the bias) for ridge regression X -> T.

    The bias row is not penalized. The system is positive definite because
    lam > 0 on every other row and the bias diagonal equals the sample count.
    """
    d = len(X[0]) + 1
    k = len(T[0])
    G = [[0.0] * d for _ in range(d)]
    B = [[0.0] * k for _ in range(d)]
    for x, t in zip(X, T):
        a = list(x) + [1.0]
        for i in range(d):
            ai = a[i]
            if ai != 0.0:
                G[i] = [g + ai * aj for g, aj in zip(G[i], a)]
                B[i] = [bb + ai * tj for bb, tj in zip(B[i], t)]
    for i in range(d - 1):
        G[i][i] += lam
    return solve(G, B)


def apply(W, x, relu):
    """Affine map x -> x W + bias, with an optional ReLU."""
    out = list(W[-1])
    for xi, Wi in zip(x, W):
        if xi != 0.0:
            out = [o + xi * w for o, w in zip(out, Wi)]
    if relu:
        out = [o if o > 0.0 else 0.0 for o in out]
    return out


def argmax_active(z):
    """Index of the largest activation, or None when no unit is active."""
    best = max(range(len(z)), key=lambda i: z[i])
    return best if z[best] > 0.0 else None


def run_once(alpha, k_bound, seed):
    """Fit the two-level readout once and score it on fresh test samples.

    Returns a dict with:
      leaf           accuracy of the top level-1 unit on bound leaves
      consistency    share of bound-leaf inputs where the top leaf's parent is
                     also the top level-2 unit
      unseen_parent  accuracy of the top level-2 unit on never-bound leaves
    """
    rng = random.Random(seed)
    centers, parent_of = make_world(rng, alpha)
    L = LEAVES_PER_PARENT
    bound = [p * L + j for p in range(N_PARENTS) for j in range(k_bound)]
    unseen = [p * L + j for p in range(N_PARENTS) for j in range(k_bound, L)]
    col = {leaf: i for i, leaf in enumerate(bound)}
    children = {p: [c for c in bound if parent_of[c] == p] for p in range(N_PARENTS)}

    X, T1, T2 = [], [], []
    for leaf in bound:
        for x in sample(rng, centers[leaf], N_TRAIN):
            t1 = [0.0] * len(bound)
            t1[col[leaf]] = 1.0
            # is-a rule: a parent target is on whenever one of its bound hyponyms is on
            t2 = [max(t1[col[c]] for c in children[p]) for p in range(N_PARENTS)]
            X.append(x)
            T1.append(t1)
            T2.append(t2)

    W1 = ridge_fit(X, T1, RIDGE_ENC)            # level 1 encoder
    Z1 = [apply(W1, x, True) for x in X]
    D1 = ridge_fit(Z1, X, RIDGE_DEC)            # level 1 decoder
    Xhat = [apply(D1, z, False) for z in Z1]
    W2 = ridge_fit(Xhat, T2, RIDGE_ENC)         # level 2 reads the reconstruction

    def readout(x):
        z1 = apply(W1, x, True)
        z2 = apply(W2, apply(D1, z1, False), True)
        return z1, z2

    leaf_hits = cons_hits = n_bound = 0
    for leaf in bound:
        for x in sample(rng, centers[leaf], N_TEST):
            z1, z2 = readout(x)
            i1, top_parent = argmax_active(z1), argmax_active(z2)
            top_leaf = None if i1 is None else bound[i1]
            leaf_hits += int(top_leaf == leaf)
            cons_hits += int(top_leaf is not None and top_parent == parent_of[top_leaf])
            n_bound += 1

    # An unseen leaf has no level-1 unit of its own. It can reach its parent
    # only by partly activating the units of its bound siblings.
    unseen_hits = n_unseen = 0
    for leaf in unseen:
        for x in sample(rng, centers[leaf], N_TEST):
            _, z2 = readout(x)
            unseen_hits += int(argmax_active(z2) == parent_of[leaf])
            n_unseen += 1

    return {
        "leaf": leaf_hits / n_bound,
        "consistency": cons_hits / n_bound,
        "unseen_parent": unseen_hits / n_unseen,
    }
