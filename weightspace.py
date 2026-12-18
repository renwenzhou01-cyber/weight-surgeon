"""Weight-space programming prototype (pure stdlib, no gradients, no training).

Core idea for the SynaLinks hackathon: a neural network as a JSON trainable
variable (architecture + weights keyed by path), edited directly in weight
space under a hard evaluation budget -- the same contract issue #390 asks for,
implemented dependency-free so it runs anywhere and can later be wrapped as a
Synalinks `NeuralNetwork` module / `KerasNetwork`-style variable.

Provided operations (all gradient-free):
  * validate()          -- shape/path/param-count checks before a candidate
                           is accepted (invalid candidates cost no evaluation)
  * forward()           -- tiny MLP inference (tanh hidden, sigmoid output)
  * sparse_repair()     -- budgeted unit-template proposals + coordinate
                           (pattern) search; not backprop. Binary 2-input
                           nets get logic-gate templates; continuous
                           multi-feature nets (one hidden layer) get unit
                           templates generated from training-batch
                           statistics (class means, projection quantiles,
                           residual correlation). Proposal statistics are
                           computed on the training batch and disclosed as
                           such; the budget counts candidate networks
                           actually evaluated on that batch.
  * grow_hidden()       -- function-preserving widening (Net2Net-style) of
                           any hidden layer: new unit starts silent
  * merge_aligned()     -- weight arithmetic (alpha merge) after aligning
                           hidden units up to permutation symmetry, layer
                           by layer, with an O(n^3) Hungarian assignment
                           (no brute-force permutations)
  * write_xor_analytic()-- zero-evaluation "write weights from scratch"
  * make_moons_tabular()-- deterministic multi-feature classification task
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import random


# ---------------------------------------------------------------- network JSON
def make_network(sizes, seed=0, scale=1.0):
    """sizes e.g. [2, 4, 1]. Weights keyed by path, JSON-serialisable."""
    rng = random.Random(seed)
    weights = {}
    for layer in range(len(sizes) - 1):
        fan_in, fan_out = sizes[layer], sizes[layer + 1]
        weights[f"dense_{layer}/kernel"] = [
            [rng.uniform(-scale, scale) for _ in range(fan_out)]
            for _ in range(fan_in)
        ]
        weights[f"dense_{layer}/bias"] = [0.0] * fan_out
    return {
        "architecture": {"sizes": list(sizes), "hidden_activation": "tanh",
                         "output_activation": "sigmoid"},
        "weights": weights,
        "description": "tiny MLP; inputs -> sigmoid output in (0,1)",
    }


def param_count(net):
    return sum(len(row) if isinstance(row, list) else 1
               for w in net["weights"].values()
               for row in (w if w and isinstance(w[0], list) else [w]))


def validate(net, max_params=10_000):
    """Return list of errors; empty == valid. Mirrors issue #390 checks."""
    errors = []
    sizes = net.get("architecture", {}).get("sizes")
    if not sizes or len(sizes) < 2 or any(s <= 0 for s in sizes):
        return ["architecture.sizes invalid"]
    expected = {}
    for layer in range(len(sizes) - 1):
        expected[f"dense_{layer}/kernel"] = (sizes[layer], sizes[layer + 1])
        expected[f"dense_{layer}/bias"] = (sizes[layer + 1],)
    for path in net["weights"]:
        if path not in expected:
            errors.append(f"unknown weight path: {path}")
    for path, shape in expected.items():
        w = net["weights"].get(path)
        if w is None:
            errors.append(f"missing weight path: {path}")
            continue
        if len(shape) == 2:
            if len(w) != shape[0] or any(len(r) != shape[1] for r in w):
                errors.append(f"{path} shape != {shape}")
        elif len(w) != shape[0]:
            errors.append(f"{path} shape != {shape}")
    if not errors and param_count(net) > max_params:
        errors.append(f"param count {param_count(net)} > max_params {max_params}")
    return errors


def forward(net, x):
    sizes = net["architecture"]["sizes"]
    a = list(x)
    for layer in range(len(sizes) - 1):
        kernel = net["weights"][f"dense_{layer}/kernel"]
        bias = net["weights"][f"dense_{layer}/bias"]
        z = [bias[j] + sum(a[i] * kernel[i][j] for i in range(len(a)))
             for j in range(sizes[layer + 1])]
        if layer == len(sizes) - 2:
            a = [1.0 / (1.0 + math.exp(-v)) for v in z]
        else:
            a = [math.tanh(v) for v in z]
    return a


def accuracy(net, data):
    ok = sum(1 for x, y in data if (forward(net, x)[0] >= 0.5) == bool(y))
    return ok / len(data)


def mse(net, data):
    return sum((forward(net, x)[0] - y) ** 2 for x, y in data) / len(data)


def to_json(net):
    return json.dumps(net)


def from_json(text):
    net = json.loads(text)
    errs = validate(net)
    if errs:
        raise ValueError("; ".join(errs))
    return net


def zero_network(sizes):
    """All-zero network: every hidden unit is dead (incoming x outgoing
    coupling means no single scalar edit changes the output)."""
    net = make_network(sizes, seed=0)
    for path, w in net["weights"].items():
        net["weights"][path] = ([[0.0] * len(row) for row in w]
                                if w and isinstance(w[0], list)
                                else [0.0] * len(w))
    return net


# ------------------------------------------------------------------- datasets
def make_moons_tabular(n=200, seed=0, noise=0.08, n_noise_features=4):
    """Deterministic two-moons task embedded in a multi-feature table.

    Features 0-1 carry the (nonlinear) moons signal; the remaining
    `n_noise_features` are standard-normal distractors, so a repair method
    must also select features. Pure stdlib, fixed seed => reproducible.
    Returns a list of (x, y) with y in {0, 1}, classes balanced.
    """
    rng = random.Random(seed)
    data = []
    for i in range(n):
        y = i % 2
        theta = rng.uniform(0.0, math.pi)
        if y == 0:      # upper moon
            x0, x1 = math.cos(theta), math.sin(theta)
        else:           # lower moon, shifted right/down (classic moons)
            x0, x1 = 1.0 - math.cos(theta), 0.5 - math.sin(theta)
        x = [x0 + rng.gauss(0.0, noise), x1 + rng.gauss(0.0, noise)]
        x += [rng.gauss(0.0, 1.0) for _ in range(n_noise_features)]
        data.append((x, y))
    rng.shuffle(data)
    return data


# ------------------------------------------------- data-statistics templates
def data_stat_templates(train, scale=2.0):
    """Candidate hidden-unit (w_in, bias) pairs from training statistics.

    Directions: the class-mean-difference (LDA-style) direction, every
    single-feature projection, and every feature pair with (+,+) / (+,-)
    sign patterns. For each direction, thresholds sit at the 20/35/50/65/80
    percentiles of the projected training data, and the direction is scaled
    by `scale / std(projection)` so tanh operates in a useful range
    regardless of feature units. No network is evaluated here; this is
    proposal generation, analogous to an agent drafting candidate units.
    """
    d = len(train[0][0])
    pos = [x for x, y in train if y]
    neg = [x for x, y in train if not y]
    if not pos or not neg:
        raise ValueError("need both classes to build templates")
    mu1 = [sum(x[i] for x in pos) / len(pos) for i in range(d)]
    mu0 = [sum(x[i] for x in neg) / len(neg) for i in range(d)]
    mean = [sum(x[i] for x, _ in train) / len(train) for i in range(d)]
    std = [math.sqrt(sum((x[i] - mean[i]) ** 2 for x, _ in train) / len(train))
           or 1.0 for i in range(d)]
    directions = []
    lda = [(mu1[i] - mu0[i]) / (std[i] ** 2) for i in range(d)]
    norm = math.sqrt(sum(v * v for v in lda)) or 1.0
    directions.append([v / norm for v in lda])
    for i in range(d):
        e = [0.0] * d
        e[i] = 1.0
        directions.append(e)
    for i, j in itertools.combinations(range(d), 2):
        for si, sj in ((1.0, 1.0), (1.0, -1.0)):
            v = [0.0] * d
            v[i] = si / math.sqrt(2.0)
            v[j] = sj / math.sqrt(2.0)
            directions.append(v)
    templates = []
    for v in directions:
        proj = sorted(sum(v[i] * x[i] for i in range(d)) for x, _ in train)
        pm = sum(proj) / len(proj)
        ps = math.sqrt(sum((p - pm) ** 2 for p in proj) / len(proj)) or 1.0
        s = scale / ps
        for q in (0.2, 0.35, 0.5, 0.65, 0.8):
            t = proj[min(len(proj) - 1, int(q * len(proj)))]
            templates.append(([s * vi for vi in v], -s * t))
    return templates


def propose_unit_templates(net, train, candidates, top_k=16):
    """Rank candidate units by correlation with the current residual.

    For each candidate (w_in, bias), h(x) = tanh(w_in.x + bias) is scored by
    |corr(h, y - p_current(x))| / std(h) on the training batch; the sign of
    the correlation sets the outgoing-weight sign. Returns the top_k as
    (w_in, bias, sign). This ranking uses training-batch statistics only --
    it proposes, the budgeted evaluation in sparse_repair() disposes.
    """
    d = len(train[0][0])
    resid = [y - forward(net, x)[0] for x, y in train]
    rm = sum(resid) / len(resid)
    scored = []
    for w, b in candidates:
        h = [math.tanh(sum(w[i] * x[i] for i in range(d)) + b)
             for x, _ in train]
        hm = sum(h) / len(h)
        cov = sum((h[k] - hm) * (resid[k] - rm)
                  for k in range(len(train))) / len(train)
        var = sum((v - hm) ** 2 for v in h) / len(h)
        scored.append((abs(cov) / math.sqrt(var + 1e-12), w, b,
                       1.0 if cov >= 0 else -1.0))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(w, b, sign) for _, w, b, sign in scored[:top_k]]


# ------------------------------------------------------- weight-space editing
def _flat_paths(net):
    """Yield (path, i, j) for every scalar weight; j=None for biases."""
    for path, w in net["weights"].items():
        if w and isinstance(w[0], list):
            for i, row in enumerate(w):
                for j in range(len(row)):
                    yield path, i, j
        else:
            for i in range(len(w)):
                yield path, i, None


def _get(net, loc):
    path, i, j = loc
    return net["weights"][path][i] if j is None else net["weights"][path][i][j]


def _set(net, loc, value):
    path, i, j = loc
    if j is None:
        net["weights"][path][i] = value
    else:
        net["weights"][path][i][j] = value


def sparse_repair(net, train, max_evaluations=300, step=1.0, seed=0,
                  top_k=16, template_passes=1):
    """Budgeted, gradient-free unit-template + pattern search in weight space.

    Each candidate that is *evaluated* on the training batch costs 1 from
    the budget, enforced here on the host side. Only strictly improving
    edits are kept, so the edit set stays sparse. Returns
    (repaired_net, stats). The validation set is never touched here.

    Phase 1 proposes whole hidden units (see module docstring for the
    binary vs continuous template sources); phase 2 is scalar pattern
    search. The template phase currently covers one hidden layer with a
    single output; deeper nets go straight to pattern search.
    """
    rng = random.Random(seed)
    best = copy.deepcopy(net)
    evals = 1  # initial scoring
    best_loss = mse(best, train)
    edited = set()
    # Phase 1: unit-level semantic rewrites. Scalar edits cannot fix a dead
    # unit (incoming x outgoing coupling: either alone changes nothing), so
    # propose whole-unit templates -- OR / AND / NAND / NOR / projections --
    # the way an LLM agent would write a unit from a plain-language goal.
    sizes = net["architecture"]["sizes"]
    templates_proposed = 0
    binary_inputs = all(v in (0.0, 1.0) for x, _ in train for v in x)
    if len(sizes) == 3 and sizes[0] == 2 and sizes[2] == 1 and binary_inputs:
        s = 4.0
        templates = [  # (w_in, bias, w_out)
            ([s, s], -2.0, s), ([s, s], -6.0, -s), ([s, s], -2.0, -s),
            ([s, s], -6.0, s), ([s, -s], -2.0, s), ([-s, s], -2.0, s),
            ([s, 0.0], -2.0, s), ([0.0, s], -2.0, s),
            ([s, 0.0], -2.0, -s), ([0.0, s], -2.0, -s),
        ]
        templates_proposed = len(templates)
        for unit in range(sizes[1]):
            for w_in, bias, w_out in templates:
                if evals >= max_evaluations:
                    break
                cand = copy.deepcopy(best)
                cand["weights"]["dense_0/kernel"][0][unit] = w_in[0]
                cand["weights"]["dense_0/kernel"][1][unit] = w_in[1]
                cand["weights"]["dense_0/bias"][unit] = bias
                cand["weights"]["dense_1/kernel"][unit][0] = w_out
                evals += 1
                loss = mse(cand, train)
                if loss < best_loss - 1e-9:
                    best, best_loss = cand, loss
                    edited.update({("dense_0/kernel", 0, unit),
                                   ("dense_0/kernel", 1, unit),
                                   ("dense_0/bias", unit, None),
                                   ("dense_1/kernel", unit, 0)})
    elif len(sizes) == 3 and sizes[2] == 1:
        # Continuous multi-feature task: unit templates from data
        # statistics, ranked per unit against the current residual.
        # (On revisit passes the residual still contains the unit's own
        # contribution -- an approximation; acceptance is always by exact
        # budgeted evaluation, so this can only waste proposals, never
        # corrupt the result.)
        candidates = data_stat_templates(train)
        templates_proposed = len(candidates)
        for _pass in range(template_passes):
            for unit in range(sizes[1]):
                if evals >= max_evaluations:
                    break
                proposals = propose_unit_templates(best, train, candidates,
                                                   top_k=top_k)
                for w_in, bias, sign in proposals:
                    for mag in (0.5, 1.0, 2.0):
                        if evals >= max_evaluations:
                            break
                        cand = copy.deepcopy(best)
                        for i in range(sizes[0]):
                            cand["weights"]["dense_0/kernel"][i][unit] = w_in[i]
                        cand["weights"]["dense_0/bias"][unit] = bias
                        cand["weights"]["dense_1/kernel"][unit][0] = sign * mag
                        evals += 1
                        loss = mse(cand, train)
                        if loss < best_loss - 1e-9:
                            best, best_loss = cand, loss
                            edited.update(
                                {("dense_0/kernel", i, unit)
                                 for i in range(sizes[0])}
                                | {("dense_0/bias", unit, None),
                                   ("dense_1/kernel", unit, 0)})
    locs = list(_flat_paths(best))
    cur_step = step
    while evals < max_evaluations and cur_step >= 0.0625 and best_loss > 1e-3:
        improved = False
        order = locs[:]
        rng.shuffle(order)
        for loc in order:
            if evals >= max_evaluations:
                break
            orig = _get(best, loc)
            for delta in (cur_step, -cur_step):
                if evals >= max_evaluations:
                    break
                cand = copy.deepcopy(best)
                _set(cand, loc, orig + delta)
                evals += 1
                loss = mse(cand, train)
                if loss < best_loss - 1e-9:
                    best, best_loss = cand, loss
                    edited.add(loc)
                    improved = True
                    break
        if not improved:
            cur_step /= 2
    stats = {"evaluations_used": evals, "budget": max_evaluations,
             "weights_edited": len(edited), "total_params": param_count(net),
             "templates_proposed": templates_proposed,
             "train_mse": round(best_loss, 6)}
    return best, stats


def random_mutation_baseline(net, train, max_evaluations=300, seed=0):
    """Same budget, blind Gaussian mutation of all weights (control group)."""
    rng = random.Random(seed)
    best = copy.deepcopy(net)
    best_loss = mse(best, train)
    evals = 1
    while evals < max_evaluations:
        cand = copy.deepcopy(best)
        for loc in _flat_paths(cand):
            _set(cand, loc, _get(cand, loc) + rng.gauss(0, 0.5))
        evals += 1
        loss = mse(cand, train)
        if loss < best_loss:
            best, best_loss = cand, loss
    return best, {"evaluations_used": evals, "train_mse": round(best_loss, 6)}


def grow_hidden(net, layer=0):
    """Function-preserving widening: append a silent unit to a hidden layer.

    `layer` indexes hidden layers (0 = first). The new unit's outgoing
    weights are 0, so outputs are bit-identical before and after growth;
    an optimizer can then tune from a known state.
    """
    sizes = net["architecture"]["sizes"]
    if not 0 <= layer < len(sizes) - 2:
        raise ValueError(f"no hidden layer {layer} in sizes {sizes}")
    out = copy.deepcopy(net)
    out["architecture"]["sizes"][layer + 1] += 1
    for row in out["weights"][f"dense_{layer}/kernel"]:
        row.append(0.0)          # incoming: arbitrary, use 0
    out["weights"][f"dense_{layer}/bias"].append(0.0)
    # outgoing silent: one zero per unit of the next layer
    out["weights"][f"dense_{layer + 1}/kernel"].append([0.0] * sizes[layer + 2])
    assert not validate(out)
    return out


def _permute_hidden(net, perm, layer=0):
    """Reorder hidden layer `layer`'s units; function is unchanged."""
    out = copy.deepcopy(net)
    k_in = out["weights"][f"dense_{layer}/kernel"]
    out["weights"][f"dense_{layer}/kernel"] = [[row[p] for p in perm]
                                               for row in k_in]
    b = out["weights"][f"dense_{layer}/bias"]
    out["weights"][f"dense_{layer}/bias"] = [b[p] for p in perm]
    k_out = out["weights"][f"dense_{layer + 1}/kernel"]
    out["weights"][f"dense_{layer + 1}/kernel"] = [k_out[p] for p in perm]
    return out


def hungarian(cost):
    """Minimum-cost assignment for a rectangular cost matrix, O(n^3).

    Pure-stdlib Hungarian algorithm (potentials / Jonker-style shortest
    augmenting path). Returns (assignment, total_cost) where
    assignment[i] is the column matched to row i; every row is matched
    when rows <= columns, otherwise the matrix is transposed internally
    and unmatched rows get -1. Costs must be non-negative.
    """
    n = len(cost)
    if n == 0:
        return [], 0.0
    m = len(cost[0])
    if any(len(row) != m for row in cost):
        raise ValueError("cost matrix must be rectangular")
    if any(v < 0 for row in cost for v in row):
        raise ValueError("costs must be non-negative")
    transposed = n > m
    a = ([[cost[i][j] for i in range(n)] for j in range(m)]
         if transposed else cost)
    n, m = len(a), len(a[0])          # now n <= m
    u = [0.0] * (n + 1)               # row potentials
    v = [0.0] * (m + 1)               # column potentials
    p = [0] * (m + 1)                 # p[j] = row matched to column j (1-based)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, -1
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    assignment = [-1] * (m if transposed else n)
    total = 0.0
    for j in range(1, m + 1):
        if p[j]:
            if transposed:
                assignment[j - 1] = p[j] - 1
            else:
                assignment[p[j] - 1] = j - 1
            total += a[p[j] - 1][j - 1]
    return assignment, total


def _unit_signature(net, layer, unit):
    """Weights identifying a hidden unit: incoming column + bias + outgoing
    row. The outgoing row is sorted so the signature is invariant to
    permutation of the *next* hidden layer (which is aligned afterwards);
    incoming coordinates already correspond because previous layers are
    aligned first."""
    incoming = [row[unit] for row in net["weights"][f"dense_{layer}/kernel"]]
    bias = [net["weights"][f"dense_{layer}/bias"][unit]]
    outgoing = sorted(net["weights"][f"dense_{layer + 1}/kernel"][unit],
                      reverse=True)
    return incoming + bias + outgoing


def merge_aligned(net_a, net_b, alpha=0.5):
    """Alpha-merge two same-architecture nets after permutation alignment.

    Naive averaging breaks under hidden-unit permutation symmetry; aligning
    B's units to A's layer by layer (Hungarian assignment on unit
    signatures, O(h^3) per layer instead of h! brute force) makes weight
    arithmetic meaningful at larger widths. Returns
    (merged, permutation, align_cost): permutation is a flat list for one
    hidden layer, else a list per hidden layer; align_cost is the full
    squared weight distance after alignment.
    """
    sizes_a = net_a["architecture"]["sizes"]
    if sizes_a != net_b["architecture"]["sizes"]:
        raise ValueError("merge_aligned needs identical architectures")
    aligned_b = copy.deepcopy(net_b)
    perms = []
    for layer in range(len(sizes_a) - 2):
        hidden = sizes_a[layer + 1]
        sig_a = [_unit_signature(net_a, layer, u) for u in range(hidden)]
        sig_b = [_unit_signature(aligned_b, layer, u) for u in range(hidden)]
        cost = [[sum((x - y) ** 2 for x, y in zip(sa, sb)) for sb in sig_b]
                for sa in sig_a]
        assignment, _ = hungarian(cost)
        # assignment[i] = B unit matching A unit i
        aligned_b = _permute_hidden(aligned_b, assignment, layer=layer)
        perms.append(assignment)
    align_cost = sum((_get(net_a, loc) - _get(aligned_b, loc)) ** 2
                     for loc in _flat_paths(net_a))
    merged = copy.deepcopy(net_a)
    for loc in _flat_paths(merged):
        _set(merged, loc, (1 - alpha) * _get(net_a, loc)
             + alpha * _get(aligned_b, loc))
    perm = perms[0] if len(perms) == 1 else perms
    return merged, perm, round(align_cost, 6)


def merge_naive(net_a, net_b, alpha=0.5):
    merged = copy.deepcopy(net_a)
    for loc in _flat_paths(merged):
        _set(merged, loc, (1 - alpha) * _get(net_a, loc)
             + alpha * _get(net_b, loc))
    return merged


def write_xor_analytic():
    """Zero-evaluation setting: hand-write XOR weights from scratch.

    Hidden unit 1 ~ OR (x1+x2), unit 2 ~ AND (x1+x2-1.5); output = OR - AND.
    No data, no evaluations -- the paper's 'write it from scratch' baseline.
    """
    net = make_network([2, 2, 1], seed=0)
    net["weights"]["dense_0/kernel"] = [[4.0, 4.0], [4.0, 4.0]]
    net["weights"]["dense_0/bias"] = [-2.0, -6.0]
    net["weights"]["dense_1/kernel"] = [[4.0], [-4.0]]
    net["weights"]["dense_1/bias"] = [-2.0]
    return net
