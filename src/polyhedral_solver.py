"""Polyhedral Load-Indexed Cut-and-Branch Solver for OptiWindNet RouteSets."""
import io
import json
import math
import sqlite3
import time
from collections import defaultdict
from math import gcd

import highspy
import networkx as nx
import numpy as np
from optiwindnet.crossings import edgeset_edgeXing_iter
from optiwindnet.mesh import make_planar_embedding

from verifier import verify_primal, verify_safe_dual_lp, instance_sha256, fraction_to_float_down


def export_instance_from_db(db_path, rid):
    """Export canonical instance JSON from OptiWindNet RouteSets SQLite v5."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    row = cur.execute("""
        SELECT n.name, t.T, t.coords, ro.R, ro.coords, b.B, b.coords, b.constraint_groups, b.constraint_vertices,
               c.topology, c.capacity, c.feeder_route, c.feeders, c.max_feeders,
               c.substation_feeders, c.max_substation_feeders, c.max_substation_loads, c.balanced, c.max_link_length,
               r.objective, r.bound, r.length, r.runtime, r.edges, m.creator
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN terminalset t ON n.terminals_id=t.digest
        JOIN rootset ro ON n.roots_id=ro.digest
        LEFT JOIN boundaryset b ON n.boundaries_id=b.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        JOIN method m ON r.method_id=m.digest
        WHERE r.id=?
    """, (rid,)).fetchone()
    con.close()
    (name, T, tcoords, R, rcoords, B, bcoords, cgroups, cverts,
     topo, cap, fr, feeders_c, mf, sub_f, max_sub_f, max_sub_l, balanced, max_ll,
     obj, bnd, Llen, rt, edges_s, creator) = row
    if fr != "segmented":
        raise RuntimeError(f"Unexpected feeder_route={fr}")
    if balanced != 0:
        raise RuntimeError(f"Unexpected balanced={balanced}")
    if not (sub_f is None and max_sub_f is None and max_sub_l is None):
        raise RuntimeError("Per-substation bounds not supported yet")
    if max_ll is not None:
        raise RuntimeError("max_link_length not supported yet")

    tc = np.load(io.BytesIO(tcoords))
    rc = np.load(io.BytesIO(rcoords))
    bc = np.load(io.BytesIO(bcoords)) if bcoords else np.empty((0, 2))
    L = nx.Graph(T=T, R=R, B=B or 0, name=name)
    VertexC = np.vstack([tc, bc, rc])
    L.graph["VertexC"] = VertexC
    if B:
        cg = json.loads(cgroups)
        cv = json.loads(cverts)
        L.graph["border"] = np.array(cv[:cg[0]], dtype=int) + T
        obs = []
        off = cg[0]
        for sz in cg[1:]:
            obs.append(np.array(cv[off:off+sz], dtype=int) + T)
            off += sz
        if obs:
            L.graph["obstacles"] = obs
    L.add_nodes_from(range(T), kind="wtg")
    L.add_nodes_from(range(-R, 0), kind="oss")
    _, A = make_planar_embedding(L)
    A_T = nx.subgraph_view(A, filter_node=lambda n: n >= 0)
    d2r = A.graph["d2roots"]

    E_T = []
    for u, v in sorted(A_T.edges()):
        a, b = (int(u), int(v)) if u < v else (int(v), int(u))
        E_T.append([a, b, float(A_T[a][b]["length"])])
    E_T.sort()

    d2roots_list = [[float(d2r[u, r]) for r in range(-R, 0)] for u in range(T)]

    crossings = []
    for xing in edgeset_edgeXing_iter(A.graph["diagonals"]):
        crossings.append([[int(min(u, v)), int(max(u, v))] for u, v in xing])

    min_f = math.ceil(T / cap)
    if feeders_c is not None:
        s = json.loads(feeders_c) if isinstance(feeders_c, str) else feeders_c
        if isinstance(s, str) and s.startswith("min"):
            add = int(s.split("+")[1]) if "+" in s else 0
            min_f = min_f + add
            max_f = min_f
        else:
            min_f = int(s)
            max_f = int(s)
    elif mf is None:
        max_f = None
    else:
        s = json.loads(mf) if isinstance(mf, str) else mf
        if isinstance(s, str) and s.startswith("min"):
            add = int(s.split("+")[1]) if "+" in s else 0
            max_f = min_f + add
        else:
            max_f = int(s)

    edges_raw = json.loads(edges_s)
    B0 = B or 0
    cplex_arcs = []
    for u in range(T):
        v = edges_raw[u]
        while v >= T:
            v = edges_raw[v - B0]
        cplex_arcs.append([int(u), int(v)])

    inst = {
        "rid": int(rid),
        "name": name,
        "T": int(T),
        "R": int(R),
        "cap": int(cap),
        "topology": topo,
        "min_f": int(min_f),
        "max_f": int(max_f) if max_f is not None else None,
        "VertexC": VertexC[:T].tolist(),
        "E_T": E_T,
        "d2roots": d2roots_list,
        "crossings": crossings,
        "cplex_creator": creator,
        "cplex_obj": float(obj),
        "cplex_bnd": float(bnd) if bnd is not None else None,
        "cplex_length": float(Llen),
        "cplex_rt": float(rt) if rt is not None else None,
        "cplex_arcs": cplex_arcs,
    }
    inst["sha256"] = instance_sha256(inst)
    return inst


def build_crossing_cliques(inst):
    """Build maximal crossing cliques from OptiWindNet exact crossing list."""
    G_conf = nx.Graph()
    for xing in inst["crossings"]:
        edges = [(min(u, v), max(u, v)) for u, v in xing]
        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                G_conf.add_edge(edges[i], edges[j])
    cliques = [sorted(c) for c in nx.find_cliques(G_conf) if len(c) >= 2]
    cliques.sort()
    return cliques


def _build_branch_model(inst, F_lb, F_ub, cliques, lp_only=False):
    """Build load-indexed model for feeder count interval [F_lb, F_ub]."""
    T = inst["T"]
    R = inst["R"]
    k = inst["cap"]
    topo = inst["topology"]
    E_T = inst["E_T"]
    d2roots = inst["d2roots"]

    best_root = []
    best_root_cost = []
    for u in range(T):
        r_idx = int(np.argmin(d2roots[u]))
        best_root.append(r_idx - R)
        best_root_cost.append(float(d2roots[u][r_idx]))

    if F_ub is not None:
        l_min = max(1, T - (F_ub - 1) * k)
    else:
        l_min = 1

    nbrs = [[] for _ in range(T)]
    for u, v, w in E_T:
        nbrs[u].append(v)
        nbrs[v].append(u)

    costs, lbs, ubs, vtypes = [], [], [], []
    def add_var(cost, lb=0.0, ub=1.0, is_int=True):
        idx = len(costs)
        costs.append(cost)
        lbs.append(lb)
        ubs.append(ub)
        vtypes.append(highspy.HighsVarType.kInteger if (is_int and not lp_only) else highspy.HighsVarType.kContinuous)
        return idx

    x_idx = {}
    for u, v, w in E_T:
        x_idx[(u, v)] = add_var(w, 0.0, 1.0, True)
        x_idx[(v, u)] = add_var(w, 0.0, 1.0, True)
    for u in range(T):
        x_idx[(u, -1)] = add_var(best_root_cost[u], 0.0, 1.0, True)

    y_idx = {}
    for u, v, _ in E_T:
        for du, dv in ((u, v), (v, u)):
            for q in range(1, k):
                y_idx[(du, dv, q)] = add_var(0.0, 0.0, 1.0, True)
    for u in range(T):
        for q in range(1, k + 1):
            ub_q = 0.0 if q < l_min else 1.0
            y_idx[(u, -1, q)] = add_var(0.0, 0.0, ub_q, True)

    rows = []
    def add_row(inds, vals, rlb, rub):
        rows.append((inds, vals, rlb, rub))

    # 1. x = sum_q y and single direction
    for u, v, _ in E_T:
        for du, dv in ((u, v), (v, u)):
            inds = [x_idx[(du, dv)]] + [y_idx[(du, dv, q)] for q in range(1, k)]
            vals = [-1.0] + [1.0] * (k - 1)
            add_row(inds, vals, 0.0, 0.0)
        add_row([x_idx[(u, v)], x_idx[(v, u)]], [1.0, 1.0], None, 1.0)
    for u in range(T):
        inds = [x_idx[(u, -1)]] + [y_idx[(u, -1, q)] for q in range(1, k + 1)]
        vals = [-1.0] + [1.0] * k
        add_row(inds, vals, 0.0, 0.0)

    # 2. Out-degree == 1 for every terminal
    for u in range(T):
        inds = [x_idx[(u, v)] for v in nbrs[u]] + [x_idx[(u, -1)]]
        add_row(inds, [1.0] * len(inds), 1.0, 1.0)

    # 3. Feeder count bounds [F_lb, F_ub]
    f_inds = [x_idx[(u, -1)] for u in range(T)]
    add_row(f_inds, [1.0] * T, float(F_lb), float(F_ub) if F_ub is not None else None)

    # 4. Maximal crossing cliques
    for clq in cliques:
        inds = []
        for u, v in clq:
            inds.append(x_idx[(u, v)])
            inds.append(x_idx[(v, u)])
        add_row(inds, [1.0] * len(inds), None, 1.0)

    if topo == "radial":
        for u in range(T):
            for q in range(2, k + 1):
                inds, vals = [], []
                if q <= k - 1:
                    for v in nbrs[u]:
                        inds.append(y_idx[(u, v, q)]); vals.append(1.0)
                inds.append(y_idx[(u, -1, q)]); vals.append(1.0)
                for w in nbrs[u]:
                    inds.append(y_idx[(w, u, q - 1)]); vals.append(-1.0)
                add_row(inds, vals, 0.0, 0.0)
            if len(nbrs[u]) > 1:
                add_row([x_idx[(w, u)] for w in nbrs[u]], [1.0] * len(nbrs[u]), None, 1.0)
            # Exact 2-cycle elimination: y[v,u,q-1] + y[u,v,q] <= Y[u,q]
            for v in nbrs[u]:
                for q in range(2, k):
                    inds = [y_idx[(v, u, q - 1)]]
                    vals = [1.0]
                    for w in nbrs[u]:
                        if w != v:
                            inds.append(y_idx[(u, w, q)]); vals.append(-1.0)
                    inds.append(y_idx[(u, -1, q)]); vals.append(-1.0)
                    add_row(inds, vals, None, 0.0)
    else:
        for u in range(T):
            inds, vals = [], []
            for v in nbrs[u]:
                for q in range(1, k):
                    inds.append(y_idx[(u, v, q)]); vals.append(float(q))
            for q in range(1, k + 1):
                inds.append(y_idx[(u, -1, q)]); vals.append(float(q))
            for w in nbrs[u]:
                for q in range(1, k):
                    inds.append(y_idx[(w, u, q)]); vals.append(-float(q))
            add_row(inds, vals, 1.0, 1.0)

            # Superadditive node cuts: g(p) = floor(p / d) for d = 1..k-1
            for d in range(1, k):
                inds, vals = [], []
                for w in nbrs[u]:
                    for p in range(d, k):
                        inds.append(y_idx[(w, u, p)]); vals.append(float(p // d))
                for q in range(d + 1, k + 1):
                    c = -float((q - 1) // d)
                    if q <= k - 1:
                        for v in nbrs[u]:
                            inds.append(y_idx[(u, v, q)]); vals.append(c)
                    inds.append(y_idx[(u, -1, q)]); vals.append(c)
                if inds:
                    add_row(inds, vals, None, 0.0)

            # Arc-specific 2-cycle-free load dominance
            for w in nbrs[u]:
                for q in range(1, k):
                    inds, vals = [], []
                    for p in range(q, k):
                        inds.append(y_idx[(w, u, p)]); vals.append(1.0)
                    for r in range(q + 1, k + 1):
                        if r <= k - 1:
                            for v in nbrs[u]:
                                if v != w:
                                    inds.append(y_idx[(u, v, r)]); vals.append(-1.0)
                        inds.append(y_idx[(u, -1, r)]); vals.append(-1.0)
                    add_row(inds, vals, None, 0.0)

    return dict(costs=costs, lbs=lbs, ubs=ubs, vtypes=vtypes, rows=rows,
                x_idx=x_idx, y_idx=y_idx, best_root=best_root, nbrs=nbrs, l_min=l_min)


def separate_cuts(inst, mod, col_val, seen_rci, seen_ext, max_cuts=150):
    """Separate connectivity, RCI, and Extended Capacity Cuts from LP solution col_val."""
    T = inst["T"]
    k = inst["cap"]
    E_T = inst["E_T"]
    x_idx = mod["x_idx"]
    y_idx = mod["y_idx"]
    nbrs = mod["nbrs"]

    xbar = {}
    adj_xbar = [[] for _ in range(T)]
    G_dir = nx.DiGraph()
    ROOT = T
    for u in range(T):
        fr = float(col_val[x_idx[(u, -1)]])
        if fr > 1e-7:
            G_dir.add_edge(u, ROOT, capacity=fr)
    for u, v, _ in E_T:
        xuv = float(col_val[x_idx[(u, v)]])
        xvu = float(col_val[x_idx[(v, u)]])
        if xuv > 1e-7:
            G_dir.add_edge(u, v, capacity=xuv)
        if xvu > 1e-7:
            G_dir.add_edge(v, u, capacity=xvu)
        xb = xuv + xvu
        if xb > 1e-7:
            xbar[(u, v)] = xb
            xbar[(v, u)] = xb
            adj_xbar[u].append((v, xb))
            adj_xbar[v].append((u, xb))

    new_rci = []

    # 1. Exact Connectivity Cuts: min-cut u -> ROOT < 1
    for u in range(T):
        if not G_dir.has_node(u) or not G_dir.has_node(ROOT):
            continue
        val, (S_part, _) = nx.minimum_cut(G_dir, u, ROOT)
        if val < 1.0 - 1e-4:
            S = frozenset(n for n in S_part if n < T)
            if S and S not in seen_rci:
                rhs = math.ceil(len(S) / k)
                out_flow = sum(float(col_val[x_idx[(a, -1)]]) for a in S)
                for a in S:
                    for b in nbrs[a]:
                        if b not in S:
                            out_flow += float(col_val[x_idx[(a, b)]])
                viol = rhs - out_flow
                if viol > 1e-4:
                    new_rci.append((viol, S, rhs))

    # 2. Exact-safe shrinking for RCI separation
    parent_uf = list(range(T))
    def find(a):
        while parent_uf[a] != a:
            parent_uf[a] = parent_uf[parent_uf[a]]
            a = parent_uf[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent_uf[rb] = ra

    for u, v, _ in E_T:
        if xbar.get((u, v), 0.0) >= 1.0 - 1e-6:
            union(u, v)

    comps = defaultdict(list)
    for u in range(T):
        comps[find(u)].append(u)
    super_nodes = list(comps.values())
    sn_id = {}
    for idx, nodes in enumerate(super_nodes):
        for u in nodes:
            sn_id[u] = idx
    nsn = len(super_nodes)
    sn_size = [len(nodes) for nodes in super_nodes]
    sn_adj = [defaultdict(float) for _ in range(nsn)]
    sn_root = [0.0] * nsn
    for u in range(T):
        su = sn_id[u]
        sn_root[su] += float(col_val[x_idx[(u, -1)]])
        for v, xb in adj_xbar[u]:
            sv = sn_id[v]
            if su != sv:
                sn_adj[su][sv] += xb
    # Each unordered cross-component edge is already accumulated once per ordered (su, sv) pair

    def eval_rci_from_sn(S_sn):
        S_nodes = []
        for idx in S_sn:
            S_nodes.extend(super_nodes[idx])
        sz = len(S_nodes)
        if sz == 0 or sz == T:
            return None
        rhs = math.ceil(sz / k)
        S_set = frozenset(S_nodes)
        if S_set in seen_rci:
            return None
        out_flow = 0.0
        for a in S_set:
            out_flow += float(col_val[x_idx[(a, -1)]])
            for b in nbrs[a]:
                if b not in S_set:
                    out_flow += float(col_val[x_idx[(a, b)]])
        viol = rhs - out_flow
        if viol > 1e-4:
            return (viol, S_set, rhs)
        return None

    candidate_S_list = []

    G_supp = nx.Graph()
    G_supp.add_nodes_from(range(nsn))
    for su in range(nsn):
        for sv, w in sn_adj[su].items():
            if w > 1e-4:
                G_supp.add_edge(su, sv)
    for cc in nx.connected_components(G_supp):
        res = eval_rci_from_sn(cc)
        if res:
            new_rci.append(res)
        if len(cc) < nsn:
            comp_cc = set(range(nsn)) - cc
            res2 = eval_rci_from_sn(comp_cc)
            if res2:
                new_rci.append(res2)

    for seed in range(nsn):
        in_S = [False] * nsn
        in_S[seed] = True
        S_sn = [seed]
        conn = [0.0] * nsn
        for nb, w in sn_adj[seed].items():
            conn[nb] = w
        cur_sz = sn_size[seed]
        cur_xbar_in = float(sn_size[seed] - 1)
        if cur_sz > 1:
            rhs0 = math.ceil(cur_sz / k)
            if rhs0 - (cur_sz - cur_xbar_in) > 1e-4:
                res = eval_rci_from_sn(S_sn)
                if res:
                    new_rci.append(res)
        for _ in range(min(nsn - 1, 40)):
            best_v = -1
            best_score = -1e9
            for v in range(nsn):
                if not in_S[v] and conn[v] > 1e-6:
                    sc = conn[v] - 0.05 * sn_root[v]
                    if sc > best_score:
                        best_score = sc
                        best_v = v
            if best_v == -1:
                break
            in_S[best_v] = True
            S_sn.append(best_v)
            cur_sz += sn_size[best_v]
            cur_xbar_in += conn[best_v] + float(sn_size[best_v] - 1)
            for nb, w in sn_adj[best_v].items():
                if not in_S[nb]:
                    conn[nb] += w
            rhs = math.ceil(cur_sz / k)
            est_viol = rhs - (cur_sz - cur_xbar_in)
            if est_viol > 1e-4:
                res = eval_rci_from_sn(S_sn)
                if res:
                    new_rci.append(res)
            if est_viol > -0.25 and cur_sz <= max(2 * k + 3, T // 2):
                candidate_S_list.append(frozenset(u for idx in S_sn for u in super_nodes[idx]))

    rci_map = {}
    for viol, S_set, rhs in new_rci:
        if S_set not in rci_map or viol > rci_map[S_set][0]:
            rci_map[S_set] = (viol, S_set, rhs)
    selected_rci = sorted(rci_map.values(), key=lambda t: -t[0])[:max_cuts]

    for _, S_set, _ in selected_rci[:40]:
        candidate_S_list.append(S_set)
    uniq_S = []
    seen_cand = set()
    for S_set in candidate_S_list:
        if S_set not in seen_cand and 2 <= len(S_set) < T:
            seen_cand.add(S_set)
            uniq_S.append(S_set)
        if len(uniq_S) >= 120:
            break

    rhos = []
    for b in range(2, k + 1):
        for a in range(1, b):
            if gcd(a, b) == 1 and not (a == 1 and b == k):
                rhos.append((a, b))

    new_ext = []
    for S_set in uniq_S:
        sz = len(S_set)
        delta_plus_term = []
        delta_plus_root = []
        delta_minus_term = []
        for u in S_set:
            if float(col_val[x_idx[(u, -1)]]) > 1e-7:
                delta_plus_root.append(u)
            for v in nbrs[u]:
                if v not in S_set:
                    if float(col_val[x_idx[(u, v)]]) > 1e-7:
                        delta_plus_term.append((u, v))
                    if float(col_val[x_idx[(v, u)]]) > 1e-7:
                        delta_minus_term.append((v, u))
        for a, b in rhos:
            if (sz * a) % b == 0:
                continue
            key = (S_set, a, b)
            if key in seen_ext:
                continue
            rhs = (sz * a + b - 1) // b
            lhs = 0.0
            for u in delta_plus_root:
                for q in range(1, k + 1):
                    yv = float(col_val[y_idx[(u, -1, q)]])
                    if yv > 1e-8:
                        lhs += ((q * a + b - 1) // b) * yv
            for u, v in delta_plus_term:
                for q in range(1, k):
                    yv = float(col_val[y_idx[(u, v, q)]])
                    if yv > 1e-8:
                        lhs += ((q * a + b - 1) // b) * yv
            for v, u in delta_minus_term:
                for q in range(1, k):
                    yv = float(col_val[y_idx[(v, u, q)]])
                    if yv > 1e-8:
                        lhs -= ((q * a) // b) * yv
            viol = rhs - lhs
            if viol > 2e-3:
                new_ext.append((viol, S_set, a, b, rhs))

    selected_ext = sorted(new_ext, key=lambda t: -t[0])[:max_cuts // 2]
    return selected_rci, selected_ext


def _build_rci_row(mod, S_set, rhs):
    x_idx = mod["x_idx"]
    nbrs = mod["nbrs"]
    inds = []
    for u in S_set:
        inds.append(x_idx[(u, -1)])
        for v in nbrs[u]:
            if v not in S_set:
                inds.append(x_idx[(u, v)])
    return (inds, [1.0] * len(inds), float(rhs), None)


def _build_ext_row(inst, mod, S_set, a, b, rhs):
    k = inst["cap"]
    y_idx = mod["y_idx"]
    nbrs = mod["nbrs"]
    inds, vals = [], []
    for u in S_set:
        for q in range(1, k + 1):
            c = (q * a + b - 1) // b
            if c != 0:
                inds.append(y_idx[(u, -1, q)]); vals.append(float(c))
        for v in nbrs[u]:
            if v not in S_set:
                for q in range(1, k):
                    cp = (q * a + b - 1) // b
                    if cp != 0:
                        inds.append(y_idx[(u, v, q)]); vals.append(float(cp))
                    cm = (q * a) // b
                    if cm != 0:
                        inds.append(y_idx[(v, u, q)]); vals.append(-float(cm))
    return (inds, vals, float(rhs), None)


def _load_into_highs(mod, extra_rows, lp_only, time_limit, threads=4, warmstart_arcs=None, inst=None):
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-6)
    nvars = len(mod["costs"])
    h.addCols(
        nvars,
        np.array(mod["costs"], dtype=np.float64),
        np.array(mod["lbs"], dtype=np.float64),
        np.array(mod["ubs"], dtype=np.float64),
        0, np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    )
    if not lp_only:
        h.changeColsIntegrality(nvars, np.arange(nvars, dtype=np.int32), np.array(mod["vtypes"]))

    all_rows = mod["rows"] + extra_rows
    rlb, rub, starts, inds, vals = [], [], [], [], []
    INF = highspy.kHighsInf
    for r_inds, r_vals, lb, ub in all_rows:
        starts.append(len(inds))
        inds.extend(r_inds)
        vals.extend(r_vals)
        rlb.append(-INF if lb is None else lb)
        rub.append(INF if ub is None else ub)
    h.addRows(
        len(all_rows),
        np.array(rlb, dtype=np.float64),
        np.array(rub, dtype=np.float64),
        len(inds),
        np.array(starts, dtype=np.int32),
        np.array(inds, dtype=np.int32),
        np.array(vals, dtype=np.float64),
    )

    if not lp_only and warmstart_arcs is not None and inst is not None:
        T = inst["T"]
        children = [[] for _ in range(T)]
        for u, v in warmstart_arcs:
            if v >= 0:
                children[v].append(u)
        sub_sz = {}
        def get_sz(u):
            if u not in sub_sz:
                sub_sz[u] = 1 + sum(get_sz(c) for c in children[u])
            return sub_sz[u]
        for u in range(T):
            get_sz(u)
        col_val = np.zeros(nvars, dtype=np.float64)
        ok_ws = True
        for u, v in warmstart_arcs:
            q = sub_sz[u]
            vv = -1 if v < 0 else v
            if (u, vv) not in mod["x_idx"] or (u, vv, q) not in mod["y_idx"]:
                ok_ws = False
                break
            if mod["ubs"][mod["y_idx"][(u, vv, q)]] < 0.5:
                ok_ws = False
                break
            col_val[mod["x_idx"][(u, vv)]] = 1.0
            col_val[mod["y_idx"][(u, vv, q)]] = 1.0
        if ok_ws:
            sol = highspy.HighsSolution()
            sol.col_value = col_val.tolist()
            sol.value_valid = True
            h.setSolution(sol)
    return h


def solve_branch(inst, F_lb, F_ub, cliques, time_limit=60.0, max_cut_rounds=12, threads=4, cutoff_ub=None):
    """Solve one feeder-count branch [F_lb, F_ub] via root cutting-plane loop + HiGHS MIP."""
    t0 = time.time()
    mod = _build_branch_model(inst, F_lb, F_ub, cliques, lp_only=False)

    h_lp = _load_into_highs(mod, [], lp_only=True, time_limit=min(30.0, time_limit), threads=threads)
    h_lp.run()
    st_lp = h_lp.modelStatusToString(h_lp.getModelStatus())
    if st_lp == "Not Set":
        raise RuntimeError("HiGHS root LP returned Not Set (check global thread-scheduler conflict)")
    if st_lp == "Infeasible":
        return dict(status="Infeasible", F_range=(F_lb, F_ub), root_lp0=float("inf"), root_lp=float("inf"),
                    safe_root_lb=float("inf"), obj=float("inf"), bnd=float("inf"), arcs=None,
                    n_rci=0, n_ext=0, nodes=0, runtime=time.time() - t0)

    if st_lp != "Optimal":
        root_lp0 = 0.0
        safe_root_lb = 0.0
        root_lp = 0.0
        extra_rows, rci_witnesses, ext_witnesses = [], [], []
    else:
        root_lp0 = h_lp.getInfo().objective_function_value
        y_dual0 = h_lp.getSolution().row_dual
        safe_root_lb = fraction_to_float_down(verify_safe_dual_lp(mod["costs"], mod["rows"], mod["lbs"], mod["ubs"], y_dual0))
        extra_rows = []
        rci_witnesses = []
        ext_witnesses = []
        seen_rci = set()
        seen_ext = set()
        prev_lp = root_lp0
        INF = highspy.kHighsInf

        for rnd in range(max_cut_rounds):
            if time.time() - t0 > 0.25 * time_limit:
                break
            col_val = np.array(h_lp.getSolution().col_value) if h_lp.modelStatusToString(h_lp.getModelStatus()) == "Optimal" else None
            rcis, exts = separate_cuts(inst, mod, col_val, seen_rci, seen_ext)
            if not rcis and not exts:
                break
            add_rlb, add_rub, add_starts, add_inds, add_vals = [], [], [], [], []
            for viol, S_set, rhs in rcis:
                seen_rci.add(S_set)
                row = _build_rci_row(mod, S_set, rhs)
                extra_rows.append(row)
                rci_witnesses.append((sorted(S_set), int(rhs)))
                add_starts.append(len(add_inds))
                add_inds.extend(row[0]); add_vals.extend(row[1])
                add_rlb.append(row[2]); add_rub.append(INF)
            for viol, S_set, a, b, rhs in exts:
                seen_ext.add((S_set, a, b))
                row = _build_ext_row(inst, mod, S_set, a, b, rhs)
                extra_rows.append(row)
                ext_witnesses.append((sorted(S_set), int(a), int(b), int(rhs)))
                add_starts.append(len(add_inds))
                add_inds.extend(row[0]); add_vals.extend(row[1])
                add_rlb.append(row[2]); add_rub.append(INF)
            h_lp.addRows(
                len(add_rlb),
                np.array(add_rlb, dtype=np.float64),
                np.array(add_rub, dtype=np.float64),
                len(add_inds),
                np.array(add_starts, dtype=np.int32),
                np.array(add_inds, dtype=np.int32),
                np.array(add_vals, dtype=np.float64),
            )
            h_lp.run()
            st_r = h_lp.modelStatusToString(h_lp.getModelStatus())
            if st_r == "Not Set":
                raise RuntimeError("HiGHS cut-round LP returned Not Set (check global thread-scheduler conflict)")
            if st_r == "Infeasible":
                return dict(status="Infeasible", F_range=(F_lb, F_ub), root_lp0=root_lp0, root_lp=float("inf"),
                            safe_root_lb=float("inf"), obj=float("inf"), bnd=float("inf"), arcs=None,
                            n_rci=len(rci_witnesses), n_ext=len(ext_witnesses), nodes=0, runtime=time.time() - t0)
            if st_r != "Optimal":
                break
            cur_lp = h_lp.getInfo().objective_function_value
            y_dual = h_lp.getSolution().row_dual
            cand_safe = fraction_to_float_down(verify_safe_dual_lp(mod["costs"], mod["rows"] + extra_rows, mod["lbs"], mod["ubs"], y_dual))
            if cand_safe > safe_root_lb:
                safe_root_lb = cand_safe
            if cur_lp - prev_lp < 1e-3 and rnd >= 2:
                prev_lp = cur_lp
                break
            prev_lp = cur_lp

        root_lp = prev_lp

    if cutoff_ub is not None and safe_root_lb >= cutoff_ub - 1e-6:
        return dict(status="PrunedByRootDual", F_range=(F_lb, F_ub), root_lp0=root_lp0, root_lp=root_lp,
                    safe_root_lb=safe_root_lb, obj=float("inf"), bnd=safe_root_lb, arcs=None,
                    n_rci=len(rci_witnesses), n_ext=len(ext_witnesses), nodes=0, runtime=time.time() - t0,
                    rci_witnesses=rci_witnesses, ext_witnesses=ext_witnesses)

    col_val = np.array(h_lp.getSolution().col_value) if h_lp.modelStatusToString(h_lp.getModelStatus()) == "Optimal" else None
    x_indices = list(mod["x_idx"].values())
    if col_val is not None and np.max(np.abs(col_val[x_indices] - np.round(col_val[x_indices]))) < 1e-6:
        arcs = []
        for (u, v), idx in mod["x_idx"].items():
            if col_val[idx] > 0.5:
                arcs.append([u, mod["best_root"][u] if v == -1 else v])
        ok, rep = verify_primal(inst, arcs, check_exact_geometry=True)
        if ok and abs(rep["cost_float"] - safe_root_lb) <= 1e-5:
            return dict(status="OptimalAtRoot", F_range=(F_lb, F_ub), root_lp0=root_lp0, root_lp=root_lp,
                        safe_root_lb=safe_root_lb, obj=rep["cost_float"], bnd=safe_root_lb, arcs=arcs,
                        n_rci=len(rci_witnesses), n_ext=len(ext_witnesses), nodes=0, runtime=time.time() - t0,
                        rci_witnesses=rci_witnesses, ext_witnesses=ext_witnesses)

    rem_t = max(1.0, time_limit - (time.time() - t0))
    ws_arcs = None  # Pure cold-start standalone
    h_mip = _load_into_highs(mod, extra_rows, lp_only=False, time_limit=rem_t, threads=threads,
                             warmstart_arcs=ws_arcs, inst=inst)
    if cutoff_ub is not None:
        h_mip.setOptionValue("objective_bound", cutoff_ub + 1e-5)
    h_mip.run()
    info = h_mip.getInfo()
    st = h_mip.modelStatusToString(h_mip.getModelStatus())
    if st not in ("Optimal", "Time limit reached", "Infeasible", "Objective bound", "Bound on objective reached"):
        raise RuntimeError(f"Unexpected HiGHS MIP status: {st!r}")
    obj = float(info.objective_function_value) if int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible) else float("inf")
    bnd = max(safe_root_lb, float(info.mip_dual_bound)) if info.mip_dual_bound < 1e20 else safe_root_lb
    arcs = None
    if obj < float("inf"):
        cv = np.array(h_mip.getSolution().col_value)
        arcs = []
        for (u, v), idx in mod["x_idx"].items():
            if cv[idx] > 0.5:
                arcs.append([u, mod["best_root"][u] if v == -1 else v])
    return dict(status=st, F_range=(F_lb, F_ub), root_lp0=root_lp0, root_lp=root_lp,
                safe_root_lb=safe_root_lb, obj=obj, bnd=bnd, arcs=arcs,
                n_rci=len(rci_witnesses), n_ext=len(ext_witnesses),
                nodes=int(info.mip_node_count), runtime=time.time() - t0,
                rci_witnesses=rci_witnesses, ext_witnesses=ext_witnesses)


def solve_instance(inst, time_limit=90.0, threads=4):
    """Solve full instance via F-disjunction + polyhedral Cut-and-Branch."""
    t0 = time.time()
    cliques = build_crossing_cliques(inst)
    min_f = inst["min_f"]
    max_f = inst["max_f"]

    if max_f is not None:
        branches = [(f, f) for f in range(min_f, max_f + 1)]
    else:
        branches = [(min_f, min_f), (min_f + 1, min_f + 1), (min_f + 2, None)]

    branches.sort(key=lambda br: br[0])  # Cold-start: always solve F=min_f first

    best_obj = float("inf")
    best_arcs = None
    branch_results = []
    for i, (flb, fub) in enumerate(branches):
        elapsed = time.time() - t0
        rem = max(5.0, (time_limit - elapsed) / max(1, len(branches) - i))
        res = solve_branch(inst, flb, fub, cliques, time_limit=rem, threads=threads,
                           cutoff_ub=best_obj if best_obj < float("inf") else None)
        branch_results.append(res)
        if res["arcs"] is not None and res["obj"] < best_obj:
            ok, rep = verify_primal(inst, res["arcs"], check_exact_geometry=True)
            if not rep["native_ok"]:
                raise RuntimeError(f"NATIVE MILP VERIFICATION FAILED on {inst['name']}: {rep['native_errors']}")
            best_obj = rep["cost_float"]
            best_arcs = res["arcs"]

    global_bnd = min(r["bnd"] for r in branch_results)
    if global_bnd > best_obj + 1e-4:
        raise RuntimeError(f"Invalid bound {global_bnd} > {best_obj}")
    gap_pct = max(0.0, (best_obj - global_bnd) / best_obj * 100.0) if best_obj < float("inf") else 100.0
    all_closed = all(r["status"] in ("Optimal", "OptimalAtRoot", "PrunedByRootDual", "Infeasible", "Objective bound", "Bound on objective reached") for r in branch_results)
    return dict(
        rid=inst["rid"], name=inst["name"], T=inst["T"], R=inst["R"],
        topology=inst["topology"], cap=inst["cap"], min_f=min_f, max_f=max_f,
        cplex_obj=inst["cplex_obj"], cplex_bnd=inst["cplex_bnd"], cplex_rt=inst["cplex_rt"],
        cplex_gap_pct=(inst["cplex_obj"] - inst["cplex_bnd"]) / inst["cplex_obj"] * 100.0,
        our_obj=best_obj, our_bnd=global_bnd, our_gap_pct=gap_pct,
        closed=all_closed and gap_pct < 1e-4,
        total_runtime=time.time() - t0,
        branches=[{k: v for k, v in r.items() if k not in ("arcs", "rci_witnesses", "ext_witnesses")} for r in branch_results],
        best_arcs=best_arcs,
        n_cliques=len(cliques),
    )
