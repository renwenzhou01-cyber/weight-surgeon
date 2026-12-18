import copy
import itertools
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from weightspace import (_permute_hidden, accuracy, data_stat_templates,
                         forward, from_json, grow_hidden, hungarian,
                         make_moons_tabular, make_network, merge_aligned,
                         merge_naive, sparse_repair, to_json, validate,
                         write_xor_analytic, zero_network)

XOR = [([0.0, 0.0], 0), ([0.0, 1.0], 1), ([1.0, 0.0], 1), ([1.0, 1.0], 0)]


def test_validate_rejects_bad_path_and_shape():
    net = make_network([2, 3, 1])
    assert validate(net) == []
    bad = copy.deepcopy(net)
    bad["weights"]["dense_9/kernel"] = [[1.0]]
    assert any("unknown" in e for e in validate(bad))
    bad2 = copy.deepcopy(net)
    bad2["weights"]["dense_0/bias"] = [0.0]
    assert validate(bad2)


def test_json_roundtrip():
    net = write_xor_analytic()
    assert accuracy(from_json(to_json(net)), XOR) == 1.0


def test_budget_enforced_and_repairs():
    net = write_xor_analytic()
    net["weights"]["dense_0/bias"][1] = 0.0  # break AND unit
    net["weights"]["dense_1/kernel"][1] = [0.0]
    repaired, stats = sparse_repair(net, XOR, max_evaluations=200, seed=1)
    assert stats["evaluations_used"] <= 200
    assert accuracy(repaired, XOR) == 1.0


def test_grow_is_function_preserving():
    net = write_xor_analytic()
    grown = grow_hidden(net)
    from weightspace import forward
    for x, _ in XOR:
        assert abs(forward(grown, x)[0] - forward(net, x)[0]) < 1e-12


def test_aligned_merge_beats_naive_on_permuted_twin():
    a = write_xor_analytic()
    b = copy.deepcopy(a)  # same function, hidden units swapped
    b["weights"]["dense_0/kernel"] = [[4.0, 4.0], [4.0, 4.0]]
    b["weights"]["dense_0/bias"] = [-6.0, -2.0]
    b["weights"]["dense_1/kernel"] = [[-4.0], [4.0]]
    assert accuracy(b, XOR) == 1.0
    aligned, perm, _ = merge_aligned(a, b)
    assert perm == [1, 0]
    assert accuracy(aligned, XOR) == 1.0
    assert accuracy(merge_naive(a, b), XOR) < 1.0


def test_hungarian_matches_brute_force():
    rng = random.Random(0)
    for n in range(1, 8):
        for _ in range(30):
            cost = [[rng.uniform(0, 5) for _ in range(n)] for _ in range(n)]
            assignment, total = hungarian(cost)
            brute = min(sum(cost[i][p[i]] for i in range(n))
                        for p in itertools.permutations(range(n)))
            assert sorted(assignment) == list(range(n))
            assert abs(total - brute) < 1e-9


def test_hungarian_rectangular_and_large():
    rng = random.Random(1)
    cost = [[rng.uniform(0, 5) for _ in range(5)] for _ in range(3)]
    assignment, _ = hungarian(cost)
    assert len(assignment) == 3 and len(set(assignment)) == 3
    cost_t = [[cost[i][j] for i in range(3)] for j in range(5)]
    assignment_t, _ = hungarian(cost_t)
    assert assignment_t.count(-1) == 2
    # width where brute force (24!) is infeasible: must still be a valid
    # permutation no worse than the identity matching
    big = [[rng.uniform(0, 5) for _ in range(24)] for _ in range(24)]
    assignment, total = hungarian(big)
    assert sorted(assignment) == list(range(24))
    assert total <= sum(big[i][i] for i in range(24))


def test_moons_tabular_deterministic_and_shaped():
    a = make_moons_tabular(n=50, seed=7, n_noise_features=4)
    b = make_moons_tabular(n=50, seed=7, n_noise_features=4)
    assert a == b
    assert all(len(x) == 6 and y in (0, 1) for x, y in a)
    assert sum(y for _, y in a) == 25


def test_data_stat_templates_shape_and_determinism():
    train = make_moons_tabular(n=80, seed=7, n_noise_features=4)
    templates = data_stat_templates(train)
    assert templates == data_stat_templates(train)
    # (1 LDA + 6 axes + 15 pairs x 2 signs) directions x 5 thresholds
    assert len(templates) == 185
    assert all(len(w) == 6 and math.isfinite(bias)
               and all(math.isfinite(v) for v in w)
               for w, bias in templates)


def test_tabular_repair_from_dead_net_within_budget():
    train = make_moons_tabular(n=200, seed=7, n_noise_features=4)
    val = make_moons_tabular(n=400, seed=99, n_noise_features=4)
    dead = zero_network([6, 8, 1])
    assert accuracy(dead, train) == 0.5
    repaired, stats = sparse_repair(dead, train, max_evaluations=1200,
                                    step=0.5, seed=1)
    assert stats["evaluations_used"] <= 1200
    assert stats["templates_proposed"] == 185
    assert accuracy(repaired, train) >= 0.99
    assert accuracy(repaired, val) >= 0.97


def test_grow_any_hidden_layer_is_function_preserving():
    net = make_network([4, 5, 3, 1], seed=2)
    x = [0.3, -0.7, 1.2, 0.1]
    for layer, sizes in ((0, [4, 6, 3, 1]), (1, [4, 5, 4, 1])):
        grown = grow_hidden(net, layer=layer)
        assert grown["architecture"]["sizes"] == sizes
        assert validate(grown) == []
        assert abs(forward(grown, x)[0] - forward(net, x)[0]) < 1e-12


def test_aligned_merge_large_hidden_permuted_twin():
    net = make_network([6, 16, 1], seed=4)
    perm = list(range(16))
    random.Random(3).shuffle(perm)
    twin = _permute_hidden(net, perm)
    data = make_moons_tabular(n=60, seed=5, n_noise_features=4)
    assert accuracy(twin, data) == accuracy(net, data)
    aligned, found, cost = merge_aligned(net, twin)
    assert sorted(found) == list(range(16))
    assert cost < 1e-9
    for x, _ in data:
        assert abs(forward(aligned, x)[0] - forward(net, x)[0]) < 1e-9
    # (no accuracy claim vs naive here: a random net's accuracy is noise;
    # the naive-vs-aligned accuracy gap is measured in experiment.py)


def test_aligned_merge_two_hidden_layers_permuted_twin():
    net = make_network([3, 4, 3, 1], seed=6)
    twin = _permute_hidden(_permute_hidden(net, [2, 0, 3, 1], layer=0),
                           [1, 2, 0], layer=1)
    aligned, perms, cost = merge_aligned(net, twin)
    assert len(perms) == 2
    assert cost < 1e-9
    for x in ([0.1, 0.2, 0.3], [-0.5, 1.0, 0.0], [2.0, -1.0, 0.5]):
        assert abs(forward(aligned, x)[0] - forward(net, x)[0]) < 1e-9
