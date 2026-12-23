"""Independent zero-trust exact primal & geometric verifier (zero optiwindnet imports)."""
from fractions import Fraction
import math


def fraction_to_float_down(frac):
    """Outward (downward) conversion of exact Fraction to binary64 float: guarantees returned float <= frac."""
    v = float(frac)
    if Fraction(v) > frac:
        v = math.nextafter(v, -math.inf)
    return v
import hashlib
import json

def _orient2d_exact(ax, ay, bx, by, cx, cy):
    """Exact sign of (b-a) x (c-a) using Python arbitrary-precision Fraction."""
    val = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 1 if val > 0 else (-1 if val < 0 else 0)

def _on_segment_exact(ax, ay, bx, by, px, py):
    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def _proper_segment_cross(p1, p2, p3, p4):
    """True iff closed segments (p1,p2) and (p3,p4) with disjoint endpoints intersect (proper, touching, or collinear overlap)."""
    ax, ay = Fraction(p1[0]), Fraction(p1[1])
    bx, by = Fraction(p2[0]), Fraction(p2[1])
    cx, cy = Fraction(p3[0]), Fraction(p3[1])
    dx, dy = Fraction(p4[0]), Fraction(p4[1])
    o1 = _orient2d_exact(ax, ay, bx, by, cx, cy)
    o2 = _orient2d_exact(ax, ay, bx, by, dx, dy)
    o3 = _orient2d_exact(cx, cy, dx, dy, ax, ay)
    o4 = _orient2d_exact(cx, cy, dx, dy, bx, by)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return True
    if o1 == 0 and _on_segment_exact(ax, ay, bx, by, cx, cy):
        return True
    if o2 == 0 and _on_segment_exact(ax, ay, bx, by, dx, dy):
        return True
    if o3 == 0 and _on_segment_exact(cx, cy, dx, dy, ax, ay):
        return True
    if o4 == 0 and _on_segment_exact(cx, cy, dx, dy, bx, by):
        return True
    return False

def instance_sha256(inst_data):
    """Deterministic SHA-256 hash of canonical exported instance."""
    canon = json.dumps({
        "rid": inst_data["rid"],
        "name": inst_data["name"],
        "T": inst_data["T"],
        "R": inst_data["R"],
        "cap": inst_data["cap"],
        "topology": inst_data["topology"],
        "min_f": inst_data["min_f"],
        "max_f": inst_data["max_f"],
        "VertexC": inst_data["VertexC"],
        "E_T": inst_data["E_T"],
        "d2roots": inst_data["d2roots"],
        "crossings": inst_data["crossings"],
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()

def verify_primal(inst_data, arcs, check_exact_geometry=True):
    """Independently verify a directed arc list [(u, v), ...] against raw instance data.
    Returns (ok: bool, report: dict).
    """
    T = inst_data["T"]
    R = inst_data["R"]
    k = inst_data["cap"]
    topo = inst_data["topology"]
    min_f = inst_data["min_f"]
    max_f = inst_data["max_f"]
    d2roots = inst_data["d2roots"]  # list of T lists of length R; root r in -R..-1 at index r + R
    VertexC = inst_data["VertexC"]

    edge_len = {}
    for u, v, w in inst_data["E_T"]:
        a, b = (u, v) if u < v else (v, u)
        edge_len[(a, b)] = w

    errors = []
    if len(arcs) != T:
        errors.append(f"Expected {T} arcs, got {len(arcs)}")

    parent = {}
    in_deg = [0] * T
    feeders = 0
    active_undir = set()
    cost_float = 0.0
    cost_frac = Fraction(0)

    for u, v in arcs:
        if not (0 <= u < T):
            errors.append(f"Invalid source terminal {u}")
            continue
        if u in parent:
            errors.append(f"Terminal {u} has multiple outgoing arcs")
            continue
        parent[u] = v
        if v < 0:
            if not (-R <= v <= -1):
                errors.append(f"Invalid root {v}")
                continue
            feeders += 1
            w = d2roots[u][v + R]
            cost_float += w
            cost_frac += Fraction(w)
        else:
            if not (0 <= v < T) or u == v:
                errors.append(f"Invalid target terminal {v} from {u}")
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edge_len:
                errors.append(f"Arc ({u},{v}) not in candidate graph A")
                continue
            if (a, b) in active_undir:
                errors.append(f"Bidirectional/duplicate edge ({a},{b})")
            active_undir.add((a, b))
            in_deg[v] += 1
            w = edge_len[(a, b)]
            cost_float += w
            cost_frac += Fraction(w)

    if len(parent) != T:
        errors.append(f"Only {len(parent)}/{T} terminals have outgoing arcs")

    # Check radial in-degree
    if topo == "radial":
        bad_in = [u for u in range(T) if in_deg[u] > 1]
        if bad_in:
            errors.append(f"Radial violation: terminals {bad_in[:5]} have in_deg > 1")

    # Check feeder count
    if feeders < min_f:
        errors.append(f"Feeder count {feeders} < min_f {min_f}")
    if max_f is not None and feeders > max_f:
        errors.append(f"Feeder count {feeders} > max_f {max_f}")

    # Check acyclicity and exact subtree loads
    children = [[] for _ in range(T)]
    roots_children = []
    for u, v in parent.items():
        if v < 0:
            roots_children.append(u)
        elif 0 <= v < T:
            children[v].append(u)

    visited = set()
    subtree_size = {}
    def dfs(u):
        stack = [(u, False)]
        while stack:
            node, done = stack.pop()
            if done:
                s = 1
                for ch in children[node]:
                    s += subtree_size[ch]
                subtree_size[node] = s
            else:
                if node in visited:
                    errors.append(f"Cycle detected at terminal {node}")
                    return
                visited.add(node)
                stack.append((node, True))
                for ch in children[node]:
                    stack.append((ch, False))

    for rch in roots_children:
        dfs(rch)
    if len(visited) != T:
        errors.append(f"Disconnected/cyclic terminals: visited {len(visited)}/{T}")

    max_load = max(subtree_size.values()) if subtree_size else 0
    if max_load > k:
        errors.append(f"Capacity violation: max subtree load {max_load} > {k}")

    # Check crossing list from OptiWindNet A
    for xing in inst_data["crossings"]:
        cnt = 0
        for u, v in xing:
            a, b = (u, v) if u < v else (v, u)
            if (a, b) in active_undir:
                cnt += 1
        if cnt > 1:
            errors.append(f"Crossing violation in A crossing group {xing}: {cnt} active")

    native_errors = list(errors)
    # Independent exact geometric orientation check on all selected terminal-terminal edges
    geom_crossings = 0
    if check_exact_geometry and not native_errors:
        elist = sorted(active_undir)
        for i in range(len(elist)):
            u, v = elist[i]
            p1, p2 = VertexC[u], VertexC[v]
            for j in range(i + 1, len(elist)):
                s, t = elist[j]
                if u == s or u == t or v == s or v == t:
                    continue
                if _proper_segment_cross(p1, p2, VertexC[s], VertexC[t]):
                    geom_crossings += 1
                    errors.append(f"Exact geometric crossing between ({u},{v}) and ({s},{t})")

    return (len(errors) == 0), {
        "ok": len(errors) == 0,
        "native_ok": len(native_errors) == 0,
        "native_errors": native_errors,
        "errors": errors,
        "feeders": feeders,
        "max_load": max_load,
        "cost_float": cost_float,
        "cost_exact_float": float(cost_frac),
        "geom_crossings": geom_crossings,
        "num_terminal_edges": len(active_undir),
    }

def verify_safe_dual_lp(c, rows, lbs, ubs, y_dual):
    """Neumaier-Shcherbina exact rational dual lower bound verification.
    LP: min c^T z  s.t.  row_lb <= A z <= row_ub,  lbs <= z <= ubs.
    Each row in `rows` is (inds, vals, rlb, rub).
    Returns exact Fraction safe lower bound valid for ANY y_dual (zero FP trust!).
    """
    n = len(c)
    c_f = [Fraction(x) for x in c]
    lb_f = [Fraction(x) for x in lbs]
    ub_f = [Fraction(x) for x in ubs]
    # Reduced cost d = c - A^T y
    d = list(c_f)
    yTb = Fraction(0)
    for (inds, vals, rlb, rub), yv in zip(rows, y_dual):
        if yv == 0.0:
            continue
        yf = Fraction(yv)
        # Dual sign convention: if yf > 0, uses rlb (must be finite); if yf < 0, uses rub (must be finite)
        if yf > 0:
            if rlb is None:
                continue  # clip invalid sign to 0
            yTb += yf * Fraction(rlb)
        else:
            if rub is None:
                continue  # clip invalid sign to 0
            yTb += yf * Fraction(rub)
        for j, aij in zip(inds, vals):
            d[j] -= yf * Fraction(aij)
    bound = yTb
    for j in range(n):
        dj = d[j]
        if dj > 0:
            bound += dj * lb_f[j]
        elif dj < 0:
            bound += dj * ub_f[j]
    return bound
