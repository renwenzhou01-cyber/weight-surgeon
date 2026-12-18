"""Reproducible experiment: budgeted weight-space editing vs baselines.

Tasks (deterministic, stdlib only, no gradients anywhere):
  A. Repair a broken XOR network by sparse weight editing under an
     evaluation budget, vs blind random mutation with the same budget.
  B. Zero-evaluation setting: hand-written analytic XOR weights.
  C. Function-preserving growth: widen hidden layer, outputs unchanged.
  D. Weight arithmetic: merge two independently repaired XOR nets --
     naive averaging vs permutation-aligned averaging.
  E. Multi-feature tabular task: two moons in features 0-1 plus 4 Gaussian
     noise features, starting from an all-zero (fully dead) [6, 8, 1] net.
     Unit templates are generated from training-batch statistics; same
     budget for the random-mutation baseline.
  F. Aligned merge at larger width: the repaired tabular net grown to 16
     hidden units vs a permuted twin of itself (16! permutations make
     brute-force alignment infeasible; Hungarian assignment is O(h^3)).

Run: python3 experiment.py   (writes results/results.json, prints table)
"""
import json
import os
import random

from weightspace import (_permute_hidden, accuracy, forward, from_json,
                         grow_hidden, make_moons_tabular, merge_aligned,
                         merge_naive, random_mutation_baseline, sparse_repair,
                         to_json, validate, write_xor_analytic, zero_network)

XOR = [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)]
# denser grid as held-out validation (never shown to the repair search)
VAL = [([x / 4, y / 4], int((x / 4 > 0.5) != (y / 4 > 0.5)))
       for x in range(5) for y in range(5) if x != 2 and y != 2]


def broken_xor():
    """Analytic XOR with one hidden unit zeroed out (the 'broken unit')."""
    net = write_xor_analytic()
    net["architecture"]["sizes"] = [2, 3, 1]
    net["weights"]["dense_0/kernel"] = [[4.0, 4.0, 0.0], [4.0, 4.0, 0.0]]
    net["weights"]["dense_0/bias"] = [-2.0, 0.0, 0.0]   # AND unit killed
    net["weights"]["dense_1/kernel"] = [[4.0], [0.0], [0.0]]
    net["weights"]["dense_1/bias"] = [-2.0]
    return net


def main():
    results = {}

    # --- B: zero-evaluation analytic write ---------------------------------
    analytic = write_xor_analytic()
    results["B_zero_eval_analytic"] = {
        "evaluations": 0, "train_acc": accuracy(analytic, XOR),
        "val_acc": accuracy(analytic, VAL)}

    # --- A: budgeted sparse repair vs random mutation ----------------------
    broken = broken_xor()
    assert not validate(broken)
    repaired, stats = sparse_repair(broken, XOR, max_evaluations=300, seed=1)
    results["A_broken_before"] = {"train_acc": accuracy(broken, XOR),
                                  "val_acc": accuracy(broken, VAL)}
    results["A_sparse_repair_budget300"] = {
        **stats, "train_acc": accuracy(repaired, XOR),
        "val_acc": accuracy(repaired, VAL)}
    mutated, mstats = random_mutation_baseline(broken, XOR, 300, seed=1)
    results["A_random_mutation_budget300"] = {
        **mstats, "train_acc": accuracy(mutated, XOR),
        "val_acc": accuracy(mutated, VAL)}

    # JSON round-trip of the repaired variable (Synalinks-style)
    rt = from_json(to_json(repaired))
    results["A_json_roundtrip_val_acc"] = accuracy(rt, VAL)

    # --- C: function-preserving growth --------------------------------------
    grown = grow_hidden(repaired)
    max_diff = max(abs(forward(grown, x)[0]
                       - forward(repaired, x)[0])
                   for x, _ in VAL)
    results["C_grow_hidden"] = {"sizes_before": repaired["architecture"]["sizes"],
                                "sizes_after": grown["architecture"]["sizes"],
                                "max_output_diff": max_diff}

    # --- D: merging two independently repaired nets -------------------------
    other_broken = broken_xor()
    other_broken["weights"]["dense_0/kernel"] = [[0.0, 4.0, 0.0],
                                                 [0.0, 4.0, 0.0]]
    other_broken["weights"]["dense_0/bias"] = [0.0, -2.0, 0.0]
    other_broken["weights"]["dense_1/kernel"] = [[0.0], [4.0], [0.0]]
    other, _ = sparse_repair(other_broken, XOR, max_evaluations=300, seed=2)
    naive = merge_naive(repaired, other)
    aligned, perm, cost = merge_aligned(repaired, other)
    results["D_merge"] = {
        "net1_val_acc": accuracy(repaired, VAL),
        "net2_val_acc": accuracy(other, VAL),
        "naive_merge_val_acc": accuracy(naive, VAL),
        "aligned_merge_val_acc": accuracy(aligned, VAL),
        "best_permutation": perm, "align_cost": cost}

    # --- E: multi-feature tabular task from a fully dead net ----------------
    train = make_moons_tabular(n=200, seed=7, n_noise_features=4)
    val = make_moons_tabular(n=400, seed=99, n_noise_features=4)
    dead = zero_network([6, 8, 1])
    assert not validate(dead)
    results["E_tabular_before"] = {"sizes": [6, 8, 1],
                                   "train_acc": accuracy(dead, train),
                                   "val_acc": accuracy(dead, val)}
    repaired_tab, tab_stats = sparse_repair(dead, train, max_evaluations=1200,
                                            step=0.5, seed=1)
    results["E_tabular_sparse_repair_budget1200"] = {
        **tab_stats, "train_acc": accuracy(repaired_tab, train),
        "val_acc": accuracy(repaired_tab, val)}
    mutated_tab, mtab_stats = random_mutation_baseline(dead, train, 1200,
                                                       seed=1)
    results["E_tabular_random_mutation_budget1200"] = {
        **mtab_stats, "train_acc": accuracy(mutated_tab, train),
        "val_acc": accuracy(mutated_tab, val)}

    # --- F: Hungarian-aligned merge at hidden width 16 ----------------------
    wide = repaired_tab
    for _ in range(8):  # function-preserving growth 8 -> 16 hidden units
        wide = grow_hidden(wide)
    perm = list(range(16))
    random.Random(3).shuffle(perm)
    twin = _permute_hidden(wide, perm)  # same function, units reordered
    naive_wide = merge_naive(wide, twin)
    aligned_wide, _found_perm, wide_cost = merge_aligned(wide, twin)
    results["F_merge_hidden16"] = {
        "sizes": wide["architecture"]["sizes"],
        "net_val_acc": accuracy(wide, val),
        "twin_val_acc": accuracy(twin, val),
        "naive_merge_val_acc": accuracy(naive_wide, val),
        "aligned_merge_val_acc": accuracy(aligned_wide, val),
        "align_cost": wide_cost,
        # the 8 grown silent units are identical zeros, so the recovered
        # permutation need not be the exact inverse -- what matters is
        # that the aligned merge reproduces the original function
        "aligned_merge_max_output_diff_vs_net": max(
            abs(forward(aligned_wide, x)[0]
                - forward(wide, x)[0])
            for x, _ in val)}

    os.makedirs("results", exist_ok=True)
    with open("results/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
