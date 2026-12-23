"""Standalone Zero-Trust Exact Rational Proof Certificate Checker.

Uses ONLY Python standard library (fractions, json, hashlib, math).
Zero imports from HiGHS, OptiWindNet, NumPy, or NetworkX.
Uses explicit ValueError checks (safe even under `python3 -O`).
Verifies:
  1. Canonical instance SHA-256 fingerprint (including VertexC coordinates).
  2. Exact primal feasibility, capacity, topology, crossing list, and
     exact arbitrary-precision segment intersection (proper crossing, endpoint
     touching, and collinear overlap) for all non-adjacent selected terminal edges.
  3. Exhaustive feeder-count disjunction and binary branching tree coverage.
  4. Independent theorem-based reconstruction of all base rows and cut witnesses
     (Maximal Crossing Cliques, RCIs, Extended Capacity Cuts).
  5. Exact rational Neumaier-Shcherbina dual lower bound (or Farkas ray) at
     EVERY leaf of the branch-and-bound tree.
"""
from fractions import Fraction
import hashlib
import json
import math
import sys


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _require_int(val, name):
    if type(val) is not int:
        raise ValueError(f"{name} must be an exact int, got {type(val).__name__}: {val!r}")


def _no_dup_pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_constant(val):
    raise ValueError(f"Non-RFC-8259 JSON constant: {val!r}")


def _check_all_finite(root):
    stack = [root]
    while stack:
        cur = stack.pop()
        if type(cur) is float:
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite JSON float value: {cur!r}")
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def _safe_float(frac):
    try:
        v = float(frac)
    except OverflowError as e:
        raise ValueError(f"Exact rational value overflows float range: {e}") from e
    if not math.isfinite(v):
        raise ValueError(f"Exact rational value is non-finite: {v}")
    return v


def _safe_float_down(frac):
    v = _safe_float(frac)
    if Fraction(v) > frac:
        v = math.nextafter(v, -math.inf)
    if not math.isfinite(v):
        raise ValueError(f"Outward-down float overflow: {v}")
    return v


def _safe_float_up(frac):
    v = _safe_float(frac)
    if Fraction(v) < frac:
        v = math.nextafter(v, math.inf)
    if not math.isfinite(v):
        raise ValueError(f"Outward-up float overflow: {v}")
    return v


def _require_finite_num(val, name):
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if type(val) is float and not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if type(val) is int and abs(val) > 10**300:
        raise ValueError(f"{name} magnitude out of bounds: {val!r}")


def validate_instance_exact(inst):
    _require(isinstance(inst, dict), "instance must be a dict")
    _require("rid" in inst, "Missing required key rid")
    _require_int(inst["rid"], "rid")
    _require("name" in inst and isinstance(inst["name"], str) and len(inst["name"]) > 0, "Missing or invalid string key name")
    for k in ("T", "R", "cap", "min_f"):
        _require_int(inst.get(k), k)
        _require(inst[k] >= 1, f"{k} must be >= 1, got {inst[k]}")
    _require(inst["cap"] >= 2, f"cap must be >= 2 in physical WFCRP domain, got {inst['cap']}")
    T, R, cap, min_f = inst["T"], inst["R"], inst["cap"], inst["min_f"]
    _require(cap <= T, f"cap={cap} exceeds T={T}")
    _require("max_f" in inst, "Missing required key max_f")
    max_f = inst["max_f"]
    if max_f is not None:
        _require_int(max_f, "max_f")
        _require(max_f >= min_f, f"max_f={max_f} < min_f={min_f}")
    derived_min_f = (T + cap - 1) // cap
    _require(min_f >= derived_min_f, f"min_f={min_f} < derived ceil(T/cap)={derived_min_f}")
    fmode = inst.get("feeder_domain_mode", "standard")
    _require(fmode in ("standard", "explicit_fixed"), f"Invalid feeder_domain_mode: {fmode!r}")
    if fmode == "standard":
        _require(min_f == derived_min_f, f"min_f={min_f} != derived ceil(T/cap)={derived_min_f} under standard feeder domain")
    else:
        _require(max_f == min_f, f"explicit_fixed feeder_domain_mode requires max_f == min_f (got {min_f}, {max_f})")
    topo = inst.get("topology")
    _require(topo in ("radial", "branched"), f"Invalid topology: {topo!r}")

    VertexC = inst.get("VertexC")
    _require(isinstance(VertexC, list) and len(VertexC) == T, f"VertexC must have length {T}")
    for i, pt in enumerate(VertexC):
        _require(isinstance(pt, (list, tuple)) and len(pt) == 2, f"VertexC[{i}] must be a 2-tuple")
        _require_finite_num(pt[0], f"VertexC[{i}][0]")
        _require_finite_num(pt[1], f"VertexC[{i}][1]")

    d2roots = inst.get("d2roots")
    _require(isinstance(d2roots, list) and len(d2roots) == T, f"d2roots must have length {T}")
    for u, row in enumerate(d2roots):
        _require(isinstance(row, list) and len(row) == R, f"d2roots[{u}] must have length {R}")
        for r_i, w in enumerate(row):
            _require_finite_num(w, f"d2roots[{u}][{r_i}]")
            _require(w > 0, f"d2roots[{u}][{r_i}] must be strictly positive, got {w}")

    E_T = inst.get("E_T")
    _require(isinstance(E_T, list), "E_T must be a list")
    seen_edges = set()
    for idx, entry in enumerate(E_T):
        _require(isinstance(entry, (list, tuple)) and len(entry) == 3, f"E_T[{idx}] must be [u, v, w]")
        u, v, w = entry
        _require_int(u, f"E_T[{idx}].u")
        _require_int(v, f"E_T[{idx}].v")
        _require(0 <= u < v < T, f"E_T[{idx}] invalid endpoints ({u}, {v}) for T={T}")
        _require((u, v) not in seen_edges, f"Duplicate edge ({u}, {v}) in E_T!")
        seen_edges.add((u, v))
        _require_finite_num(w, f"E_T[{idx}].w")
        _require(w > 0, f"E_T[{idx}].w must be strictly positive, got {w}")

    crossings = inst.get("crossings")
    _require(isinstance(crossings, list), "crossings must be a list")
    for idx, xing in enumerate(crossings):
        _require(isinstance(xing, list) and len(xing) >= 2, f"crossings[{idx}] must have >= 2 edges")
        x_seen = set()
        for e in xing:
            _require(isinstance(e, (list, tuple)) and len(e) == 2, f"crossings[{idx}] invalid edge {e!r}")
            u, v = e
            _require_int(u, f"crossings[{idx}].u")
            _require_int(v, f"crossings[{idx}].v")
            a, b = (u, v) if u < v else (v, u)
            _require((a, b) in seen_edges, f"crossings[{idx}] edge ({a}, {b}) not in E_T")
            _require((a, b) not in x_seen, f"crossings[{idx}] duplicate edge ({a}, {b})")
            x_seen.add((a, b))


def orient2d_exact(ax, ay, bx, by, cx, cy):
    val = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 1 if val > 0 else (-1 if val < 0 else 0)


def _on_segment(ax, ay, bx, by, px, py):
    return (min(ax, bx) <= px <= max(ax, bx)) and (min(ay, by) <= py <= max(ay, by))


def segments_intersect_disjoint_endpoints(p1, p2, p3, p4):
    """Exact rational intersection test for closed segments with distinct endpoints.
    Detects proper crossings, interior touching, and collinear overlap."""
    ax, ay = Fraction(p1[0]), Fraction(p1[1])
    bx, by = Fraction(p2[0]), Fraction(p2[1])
    cx, cy = Fraction(p3[0]), Fraction(p3[1])
    dx, dy = Fraction(p4[0]), Fraction(p4[1])
    o1 = orient2d_exact(ax, ay, bx, by, cx, cy)
    o2 = orient2d_exact(ax, ay, bx, by, dx, dy)
    o3 = orient2d_exact(cx, cy, dx, dy, ax, ay)
    o4 = orient2d_exact(cx, cy, dx, dy, bx, by)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return True
    if o1 == 0 and _on_segment(ax, ay, bx, by, cx, cy):
        return True
    if o2 == 0 and _on_segment(ax, ay, bx, by, dx, dy):
        return True
    if o3 == 0 and _on_segment(cx, cy, dx, dy, ax, ay):
        return True
    if o4 == 0 and _on_segment(cx, cy, dx, dy, bx, by):
        return True
    return False


def canonical_sha256(inst):
    canon = json.dumps({
        "rid": inst["rid"],
        "name": inst["name"],
        "T": inst["T"],
        "R": inst["R"],
        "cap": inst["cap"],
        "topology": inst["topology"],
        "min_f": inst["min_f"],
        "max_f": inst["max_f"],
        "VertexC": inst["VertexC"],
        "E_T": inst["E_T"],
        "d2roots": inst["d2roots"],
        "crossings": inst["crossings"],
        **({"feeder_domain_mode": inst["feeder_domain_mode"]} if "feeder_domain_mode" in inst else {}),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def verify_primal_exact(inst, arcs):
    T = inst["T"]
    R = inst["R"]
    k = inst["cap"]
    topo = inst["topology"]
    _require(topo in ("radial", "branched"), f"Invalid topology: {topo!r}")
    min_f = inst["min_f"]
    max_f = inst["max_f"]
    d2roots = inst["d2roots"]
    VertexC = inst["VertexC"]

    edge_len = {}
    for u, v, w in inst["E_T"]:
        a, b = (u, v) if u < v else (v, u)
        edge_len[(a, b)] = w

    _require(isinstance(arcs, list), "primal_arcs must be a list")
    _require(len(arcs) == T, f"Expected {T} arcs, got {len(arcs)}")
    for idx_a, pair in enumerate(arcs):
        _require(isinstance(pair, (list, tuple)) and len(pair) == 2, f"primal_arcs[{idx_a}] must be a 2-tuple")
        _require_int(pair[0], f"primal_arcs[{idx_a}][0]")
        _require_int(pair[1], f"primal_arcs[{idx_a}][1]")
    parent = {}
    in_deg = [0] * T
    feeders = 0
    active_undir = set()
    cost_frac = Fraction(0)

    for u, v in arcs:
        _require(0 <= u < T and u not in parent, f"Invalid/duplicate source {u}")
        parent[u] = v
        if v < 0:
            _require(-R <= v <= -1, f"Invalid root {v}")
            feeders += 1
            cost_frac += Fraction(d2roots[u][v + R])
        else:
            _require(0 <= v < T and u != v, f"Invalid target {v} from {u}")
            a, b = (u, v) if u < v else (v, u)
            _require((a, b) in edge_len, f"Arc {(u,v)} not in A")
            _require((a, b) not in active_undir, f"Duplicate/bidirectional edge {(a,b)}")
            active_undir.add((a, b))
            in_deg[v] += 1
            cost_frac += Fraction(edge_len[(a, b)])

    if topo == "radial":
        _require(all(d <= 1 for d in in_deg), "Radial in-degree violation")
    _require(feeders >= min_f, f"Too few feeders: {feeders} < {min_f}")
    if max_f is not None:
        _require(feeders <= max_f, f"Too many feeders: {feeders} > {max_f}")

    children = [[] for _ in range(T)]
    roots_ch = []
    for u, v in parent.items():
        if v < 0:
            roots_ch.append(u)
        else:
            children[v].append(u)
    visited = set()
    sub_sz = {}
    for rch in roots_ch:
        stack = [(rch, False)]
        while stack:
            node, done = stack.pop()
            if done:
                sub_sz[node] = 1 + sum(sub_sz[c] for c in children[node])
            else:
                _require(node not in visited, "Cycle detected")
                visited.add(node)
                stack.append((node, True))
                for c in children[node]:
                    stack.append((c, False))
    _require(len(visited) == T, "Disconnected nodes")
    _require(max(sub_sz.values()) <= k, f"Capacity violated: {max(sub_sz.values())} > {k}")

    for xing in inst["crossings"]:
        cnt = sum(1 for u, v in xing if (min(u, v), max(u, v)) in active_undir)
        _require(cnt <= 1, f"Crossing violation in {xing}")

    elist = sorted(active_undir)
    for i in range(len(elist)):
        u, v = elist[i]
        for j in range(i + 1, len(elist)):
            s, t = elist[j]
            if len({u, v, s, t}) == 4:
                _require(
                    not segments_intersect_disjoint_endpoints(VertexC[u], VertexC[v], VertexC[s], VertexC[t]),
                    f"Exact geometric intersection between {(u,v)} and {(s,t)}"
                )

    return cost_frac, feeders, max(sub_sz.values())


def rebuild_branch_lp(inst, F_lb, F_ub, clique_witnesses, rci_witnesses, ext_witnesses, cut_witnesses=None):
    T = inst["T"]
    R = inst["R"]
    k = inst["cap"]
    topo = inst["topology"]
    _require(topo in ("radial", "branched"), f"Invalid topology: {topo!r}")
    E_T = inst["E_T"]
    d2roots = inst["d2roots"]

    best_root_cost = [min(Fraction(w) for w in d2roots[u]) for u in range(T)]
    l_min = max(1, T - (F_ub - 1) * k) if F_ub is not None else 1

    nbrs = [[] for _ in range(T)]
    for u, v, _ in E_T:
        nbrs[u].append(v)
        nbrs[v].append(u)

    conflict_pairs = set()
    for xing in inst["crossings"]:
        es = [(min(u, v), max(u, v)) for u, v in xing]
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = (es[i], es[j]) if es[i] < es[j] else (es[j], es[i])
                conflict_pairs.add((a, b))
    _require(isinstance(clique_witnesses, list), "clique_witnesses must be a list")
    for clq in clique_witnesses:
        _require(isinstance(clq, list), "Each clique witness must be a list of edges")
        for edge_pair in clq:
            _require(isinstance(edge_pair, (list, tuple)) and len(edge_pair) == 2, f"Invalid clique edge {edge_pair!r}")
            _require_int(edge_pair[0], "clique.u"); _require_int(edge_pair[1], "clique.v")
        _require(len(clq) >= 2, "Clique size < 2")
        es = [(min(u, v), max(u, v)) for u, v in clq]
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = (es[i], es[j]) if es[i] < es[j] else (es[j], es[i])
                _require((a, b) in conflict_pairs, f"Invalid clique witness pair {(a,b)}")

    costs, lbs, ubs = [], [], []
    def add_var(c_frac, lb=Fraction(0), ub=Fraction(1)):
        idx = len(costs)
        costs.append(c_frac)
        lbs.append(lb)
        ubs.append(ub)
        return idx

    x_idx = {}
    for u, v, w in E_T:
        wf = Fraction(w)
        x_idx[(u, v)] = add_var(wf)
        x_idx[(v, u)] = add_var(wf)
    for u in range(T):
        x_idx[(u, -1)] = add_var(best_root_cost[u])

    y_idx = {}
    for u, v, _ in E_T:
        for du, dv in ((u, v), (v, u)):
            for q in range(1, k):
                y_idx[(du, dv, q)] = add_var(Fraction(0))
    for u in range(T):
        for q in range(1, k + 1):
            ub_q = Fraction(0) if q < l_min else Fraction(1)
            y_idx[(u, -1, q)] = add_var(Fraction(0), Fraction(0), ub_q)

    rows = []
    def add_row(inds, vals, rlb, rub):
        rows.append((inds, vals, rlb, rub))

    for u, v, _ in E_T:
        for du, dv in ((u, v), (v, u)):
            inds = [x_idx[(du, dv)]] + [y_idx[(du, dv, q)] for q in range(1, k)]
            vals = [-1] + [1] * (k - 1)
            add_row(inds, vals, 0, 0)
        add_row([x_idx[(u, v)], x_idx[(v, u)]], [1, 1], None, 1)
    for u in range(T):
        inds = [x_idx[(u, -1)]] + [y_idx[(u, -1, q)] for q in range(1, k + 1)]
        vals = [-1] + [1] * k
        add_row(inds, vals, 0, 0)

    for u in range(T):
        inds = [x_idx[(u, v)] for v in nbrs[u]] + [x_idx[(u, -1)]]
        add_row(inds, [1] * len(inds), 1, 1)

    add_row([x_idx[(u, -1)] for u in range(T)], [1] * T, F_lb, F_ub)

    for clq in clique_witnesses:
        inds = []
        for u, v in clq:
            inds.append(x_idx[(u, v)])
            inds.append(x_idx[(v, u)])
        add_row(inds, [1] * len(inds), None, 1)

    if topo == "radial":
        for u in range(T):
            for q in range(2, k + 1):
                inds, vals = [], []
                if q <= k - 1:
                    for v in nbrs[u]:
                        inds.append(y_idx[(u, v, q)]); vals.append(1)
                inds.append(y_idx[(u, -1, q)]); vals.append(1)
                for w in nbrs[u]:
                    inds.append(y_idx[(w, u, q - 1)]); vals.append(-1)
                add_row(inds, vals, 0, 0)
            if len(nbrs[u]) > 1:
                add_row([x_idx[(w, u)] for w in nbrs[u]], [1] * len(nbrs[u]), None, 1)
            for v in nbrs[u]:
                for q in range(2, k):
                    inds = [y_idx[(v, u, q - 1)]]
                    vals = [1]
                    for w in nbrs[u]:
                        if w != v:
                            inds.append(y_idx[(u, w, q)]); vals.append(-1)
                    inds.append(y_idx[(u, -1, q)]); vals.append(-1)
                    add_row(inds, vals, None, 0)
    else:
        for u in range(T):
            inds, vals = [], []
            for v in nbrs[u]:
                for q in range(1, k):
                    inds.append(y_idx[(u, v, q)]); vals.append(q)
            for q in range(1, k + 1):
                inds.append(y_idx[(u, -1, q)]); vals.append(q)
            for w in nbrs[u]:
                for q in range(1, k):
                    inds.append(y_idx[(w, u, q)]); vals.append(-q)
            add_row(inds, vals, 1, 1)

            for d in range(1, k):
                inds, vals = [], []
                for w in nbrs[u]:
                    for p in range(d, k):
                        inds.append(y_idx[(w, u, p)]); vals.append(p // d)
                for q in range(d + 1, k + 1):
                    c = -((q - 1) // d)
                    if q <= k - 1:
                        for v in nbrs[u]:
                            inds.append(y_idx[(u, v, q)]); vals.append(c)
                    inds.append(y_idx[(u, -1, q)]); vals.append(c)
                if inds:
                    add_row(inds, vals, None, 0)

            for w in nbrs[u]:
                for q in range(1, k):
                    inds, vals = [], []
                    for p in range(q, k):
                        inds.append(y_idx[(w, u, p)]); vals.append(1)
                    for r in range(q + 1, k + 1):
                        if r <= k - 1:
                            for v in nbrs[u]:
                                if v != w:
                                    inds.append(y_idx[(u, v, r)]); vals.append(-1)
                        inds.append(y_idx[(u, -1, r)]); vals.append(-1)
                    add_row(inds, vals, None, 0)

    # Rebuild RCI and Extended Capacity Cut rows in exact order (preserving multi-round correspondence!)
    def _append_rci(S_list):
        _require(isinstance(S_list, list), "RCI witness must be a list")
        for u in S_list:
            _require_int(u, "RCI vertex")
            _require(0 <= u < T, f"RCI vertex out of bounds: {u}")
        S_set = set(S_list)
        _require(len(S_set) == len(S_list) and 1 <= len(S_set) < T, "Invalid RCI S")
        rhs = (len(S_set) + k - 1) // k
        inds, vals = [], []
        for u in S_set:
            inds.append(x_idx[(u, -1)]); vals.append(1)
            for v in nbrs[u]:
                if v not in S_set:
                    inds.append(x_idx[(u, v)]); vals.append(1)
        add_row(inds, vals, rhs, None)

    def _append_ext(ext_item):
        _require(isinstance(ext_item, (list, tuple)) and len(ext_item) == 3, "Ext witness must be [S, a, b]")
        S_list, a, b = ext_item
        _require(isinstance(S_list, list), "Ext witness S must be a list")
        _require_int(a, "ext.a"); _require_int(b, "ext.b")
        _require(a >= 1 and b >= 1, f"Invalid extended cut multiplier ({a}, {b})")
        for u in S_list:
            _require_int(u, "Ext vertex")
            _require(0 <= u < T, f"Ext vertex out of bounds: {u}")
        S_set = set(S_list)
        _require(len(S_set) == len(S_list) and 1 <= len(S_set) < T, "Invalid Ext S")
        rhs = (len(S_set) * a + b - 1) // b
        inds, vals = [], []
        for u in S_set:
            for q in range(1, k + 1):
                c = (q * a + b - 1) // b
                if c != 0 and (u, -1, q) in y_idx:
                    inds.append(y_idx[(u, -1, q)]); vals.append(c)
            for v in nbrs[u]:
                if v not in S_set:
                    for q in range(1, k):
                        cp = (q * a + b - 1) // b
                        if cp != 0:
                            inds.append(y_idx[(u, v, q)]); vals.append(cp)
                        cm = (q * a) // b
                        if cm != 0:
                            inds.append(y_idx[(v, u, q)]); vals.append(-cm)
        add_row(inds, vals, rhs, None)

    if cut_witnesses is not None:
        _require(isinstance(cut_witnesses, list), "cut_witnesses must be a list")
        for cw in cut_witnesses:
            _require(isinstance(cw, (list, tuple)) and len(cw) >= 2, f"Malformed cut witness: {cw!r}")
            tag = cw[0]
            if tag == "rci":
                _require(len(cw) == 2, f"Malformed rci cut witness: {cw!r}")
                _append_rci(cw[1])
            elif tag == "ext":
                _require(len(cw) == 4, f"Malformed ext cut witness: {cw!r}")
                _append_ext((cw[1], cw[2], cw[3]))
            else:
                raise ValueError(f"Unknown cut witness tag: {tag!r}")
    else:
        _require(isinstance(rci_witnesses, list), "rci_witnesses must be a list")
        for S_list in rci_witnesses:
            _append_rci(S_list)
        _require(isinstance(ext_witnesses, list), "ext_witnesses must be a list")
        for ext_item in ext_witnesses:
            _append_ext(ext_item)

    return costs, lbs, ubs, rows


def safe_dual_bound(costs, lbs, ubs, rows, y_dual_sparse, is_farkas=False):
    n = len(costs)
    d = [Fraction(0)] * n if is_farkas else list(costs)
    yTb = Fraction(0)
    _require(isinstance(y_dual_sparse, list), "y_dual_sparse must be a list")
    for entry in y_dual_sparse:
        _require(isinstance(entry, (list, tuple)) and len(entry) == 2, f"Malformed dual entry: {entry!r}")
        ridx, yv = entry
        _require(type(ridx) is int and 0 <= ridx < len(rows), f"Row index out of bounds: {ridx}")
        _require_finite_num(yv, f"y_dual[{ridx}]")
        yf = Fraction(yv)
        if yf == 0:
            continue
        inds, vals, rlb, rub = rows[ridx]
        if yf > 0:
            if rlb is None:
                continue
            yTb += yf * Fraction(rlb)
        else:
            if rub is None:
                continue
            yTb += yf * Fraction(rub)
        for j, aij in zip(inds, vals):
            d[j] -= yf * aij
    bound = yTb
    for j in range(n):
        dj = d[j]
        if dj > 0:
            bound += dj * lbs[j]
        elif dj < 0:
            bound += dj * ubs[j]
    return bound


def verify_tree_node(root_node, costs, lbs, ubs, rows, leaves_stats):
    """Iteratively verify a binary B&B proof tree (immune to Python RecursionError)."""
    global_lb = None
    stack = [("enter", root_node)]
    while stack:
        action, payload = stack.pop()
        if action == "exit":
            var, old_lb, old_ub = payload
            lbs[var] = old_lb
            ubs[var] = old_ub
            continue
        if action == "enter_fixed":
            v_fix, new_lb, new_ub, child_node = payload
            old_lb, old_ub = lbs[v_fix], ubs[v_fix]
            lbs[v_fix], ubs[v_fix] = new_lb, new_ub
            stack.append(("exit", (v_fix, old_lb, old_ub)))
            stack.append(("enter", child_node))
            continue
        node = payload
        _require(isinstance(node, dict) and "type" in node, "Tree node must be a dict with 'type'")
        ntype = node["type"]
        if ntype == "leaf":
            _require("y_dual_sparse" in node, "Leaf node missing 'y_dual_sparse'")
            is_farkas = node.get("infeasible", False)
            _require(type(is_farkas) is bool, "Leaf 'infeasible' must be a bool")
            lb_val = safe_dual_bound(costs, lbs, ubs, rows, node["y_dual_sparse"], is_farkas=is_farkas)
            if is_farkas:
                _require(lb_val > 0, f"Farkas ray failed to prove infeasibility: lb={_safe_float(lb_val)}")
                leaves_stats["farkas"] += 1
            else:
                leaves_stats["dual"] += 1
                global_lb = lb_val if global_lb is None else min(global_lb, lb_val)
        elif ntype == "branch":
            for req_k in ("var", "left", "right"):
                _require(req_k in node, f"Branch node missing {req_k!r}")
            var = node["var"]
            _require_int(var, "branch.var")
            _require(0 <= var < len(costs), f"Invalid branch var {var}")
            _require(lbs[var] == Fraction(0) and ubs[var] == Fraction(1), f"Branching on already fixed var {var}")
            stack.append(("enter_fixed", (var, Fraction(1), Fraction(1), node["right"])))
            stack.append(("enter_fixed", (var, Fraction(0), Fraction(0), node["left"])))
        else:
            raise ValueError(f"Unknown node type: {ntype}")
    return global_lb


def _loads_json_strict(text, label="<string>"):
    try:
        obj = json.loads(text, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError, OverflowError, UnicodeDecodeError) as e:
        raise ValueError(f"Malformed JSON in {label}: {e}") from e
    _check_all_finite(obj)
    return obj


def _load_json_strict(path):
    try:
        with open(path) as f:
            text = f.read()
    except OSError as e:
        raise ValueError(f"Cannot read JSON file {path}: {e}") from e
    return _loads_json_strict(text, label=str(path))


def verify_certificate_file(cert_path):
    cert = _load_json_strict(cert_path)
    _require(isinstance(cert, dict), "Certificate root must be a JSON object")
    _require(cert.get("schema") == "dk9-optiwindnet-exact-cert-v1", f"Unsupported certificate schema: {cert.get('schema')!r}")
    for req_top in ("instance", "instance_sha256", "primal_arcs", "clique_witnesses", "f_branches"):
        _require(req_top in cert, f"Missing required top-level key {req_top!r}")
    _require(isinstance(cert["instance_sha256"], str), "instance_sha256 must be a string")
    _require(isinstance(cert["f_branches"], list), "f_branches must be a list")
    inst = cert["instance"]
    validate_instance_exact(inst)
    _require(canonical_sha256(inst) == cert["instance_sha256"], "Instance SHA-256 mismatch!")

    ub_exact, feeders, max_load = verify_primal_exact(inst, cert["primal_arcs"])

    _require_int(inst["T"], "T")
    _require_int(inst["R"], "R")
    _require_int(inst["cap"], "cap")
    min_f = inst["min_f"]
    max_f = inst["max_f"]
    _require_int(min_f, "min_f")
    if max_f is not None:
        _require_int(max_f, "max_f")
        _require(max_f >= min_f, f"max_f={max_f} < min_f={min_f}")
    _require(len(cert["f_branches"]) >= 1, "Empty f_branches!")
    for fb in cert["f_branches"]:
        _require(isinstance(fb, dict), "Each f_branch must be a dict")
        for req_fb in ("F_lb", "F_ub", "rci_witnesses", "ext_witnesses", "tree"):
            _require(req_fb in fb, f"f_branch missing required key {req_fb!r}")
        _require(isinstance(fb["rci_witnesses"], list), "rci_witnesses must be a list")
        _require(isinstance(fb["ext_witnesses"], list), "ext_witnesses must be a list")
        _require_int(fb["F_lb"], "F_lb")
        if fb["F_ub"] is not None:
            _require_int(fb["F_ub"], "F_ub")
    f_branches = sorted(cert["f_branches"], key=lambda b: b["F_lb"])
    expected_next = min_f
    for fb in f_branches:
        _require(expected_next is not None, f"Redundant/overlapping F-branch after unbounded F_ub: {fb['F_lb']}")
        _require(fb["F_lb"] == expected_next, f"Gap in F-partition: expected {expected_next}, got {fb['F_lb']}")
        if fb["F_ub"] is None:
            expected_next = None
        else:
            _require(fb["F_ub"] >= fb["F_lb"], "F_ub < F_lb")
            expected_next = fb["F_ub"] + 1
    if max_f is None:
        _require(expected_next is None, "Unbounded max_f not covered up to infinity!")
    else:
        _require(expected_next == max_f + 1, f"max_f={max_f} not covered (ended at {expected_next})")

    global_lb = None
    total_leaves = {"dual": 0, "farkas": 0}
    total_rci = 0
    total_ext = 0
    for fb in f_branches:
        cw = fb.get("cut_witnesses")
        if cw is not None:
            _require(isinstance(cw, list), "cut_witnesses must be a list")
            cw_rcis = [x[1] for x in cw if isinstance(x, (list, tuple)) and len(x) == 2 and x[0] == "rci"]
            cw_exts = [[x[1], x[2], x[3]] for x in cw if isinstance(x, (list, tuple)) and len(x) == 4 and x[0] == "ext"]
            if "rci_witnesses" in fb:
                _require(isinstance(fb["rci_witnesses"], list), "Legacy rci_witnesses must be a list")
                for _ri, _S in enumerate(fb["rci_witnesses"]):
                    _require(isinstance(_S, list), f"Legacy rci_witnesses[{_ri}] must be a list")
                    for _vi, _v in enumerate(_S):
                        _require_int(_v, f"Legacy rci_witnesses[{_ri}][{_vi}]")
                _require(fb["rci_witnesses"] == cw_rcis, "Legacy rci_witnesses mismatch cut_witnesses")
            if "ext_witnesses" in fb:
                _require(isinstance(fb["ext_witnesses"], list), "Legacy ext_witnesses must be a list")
                for _ei, _ew in enumerate(fb["ext_witnesses"]):
                    _require(isinstance(_ew, list) and len(_ew) == 3, f"Legacy ext_witnesses[{_ei}] malformed")
                    _S, _a, _b = _ew
                    _require(isinstance(_S, list), f"Legacy ext_witnesses[{_ei}].S must be a list")
                    for _vi, _v in enumerate(_S):
                        _require_int(_v, f"Legacy ext_witnesses[{_ei}].S[{_vi}]")
                    _require_int(_a, f"Legacy ext_witnesses[{_ei}].a")
                    _require_int(_b, f"Legacy ext_witnesses[{_ei}].b")
                _require(fb["ext_witnesses"] == cw_exts, "Legacy ext_witnesses mismatch cut_witnesses")
            total_rci += sum(1 for x in cw if isinstance(x, (list, tuple)) and len(x) >= 1 and x[0] == "rci")
            total_ext += sum(1 for x in cw if isinstance(x, (list, tuple)) and len(x) >= 1 and x[0] == "ext")
        else:
            total_rci += len(fb["rci_witnesses"])
            total_ext += len(fb["ext_witnesses"])
        costs, lbs, ubs, rows = rebuild_branch_lp(
            inst, fb["F_lb"], fb["F_ub"],
            cert["clique_witnesses"], fb["rci_witnesses"], fb["ext_witnesses"],
            cut_witnesses=cw,
        )
        lb_branch = verify_tree_node(fb["tree"], costs, lbs, ubs, rows, total_leaves)
        if lb_branch is not None:
            global_lb = lb_branch if global_lb is None else min(global_lb, lb_branch)

    _require(global_lb is not None, "All leaves infeasible yet primal exists!")
    abs_gap = ub_exact - global_lb
    _require(ub_exact > 0, f"ub_exact must be positive, got {_safe_float(ub_exact)}")
    rel_gap = _safe_float(abs_gap / ub_exact)
    _require(abs_gap >= 0, f"Impossible in exact arithmetic: LB > UB ({_safe_float(global_lb)} > {_safe_float(ub_exact)})")
    _require(abs_gap <= Fraction(1, 10000), f"Certificate gap too large: {_safe_float(abs_gap):.6e} m > 1e-4 m")
    return {
        "rid": inst["rid"],
        "name": inst["name"],
        "topology": inst["topology"],
        "cap": inst["cap"],
        "ub_exact": _safe_float_up(ub_exact),
        "lb_exact": _safe_float_down(global_lb),
        "abs_gap_m": _safe_float_up(abs_gap),
        "ub_exact_rational": f"{ub_exact.numerator}/{ub_exact.denominator}",
        "lb_exact_rational": f"{global_lb.numerator}/{global_lb.denominator}",
        "abs_gap_rational": f"{abs_gap.numerator}/{abs_gap.denominator}",
        "rel_gap_pct": _safe_float_up((abs_gap * 100) / ub_exact),
        "dual_leaves": total_leaves["dual"],
        "farkas_leaves": total_leaves["farkas"],
        "n_rci": total_rci,
        "n_ext": total_ext,
        "feeders": feeders,
        "max_load": max_load,
        "exact_zero_gap": bool(abs_gap == 0),
        "certification_status": "exact_zero_gap" if abs_gap == 0 else "certified_bound_tol_1e-4m",
        "certified_tol_m": 1e-4,
        "feeder_domain_mode": inst.get("feeder_domain_mode", "standard"),
        "min_f": min_f,
        "max_f": max_f,
        "instance_sha256": cert["instance_sha256"],
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 -O src/verify_certificate.py <cert1.json> [cert2.json ...]")
    for path in sys.argv[1:]:
        rep = verify_certificate_file(path)
        tag = "CERTIFIED EXACT ZERO-GAP" if rep["exact_zero_gap"] else "CERTIFIED BOUND <=1e-4m"
        print(
            f"[{tag}] id={rep['rid']:5d} {rep['name']:18s} {rep['topology']:8s} k={rep['cap']:2d} | "
            f"UB={rep['ub_exact']:10.4f} LB={rep['lb_exact']:10.4f} | abs_gap={rep['abs_gap_m']:.2e} m ({rep['rel_gap_pct']:.6f}%) | "
            f"leaves={rep['dual_leaves']}D+{rep['farkas_leaves']}F rci={rep['n_rci']} ext={rep['n_ext']} F=[{rep['min_f']},{rep['max_f']}] ({rep['feeder_domain_mode']})"
        )
