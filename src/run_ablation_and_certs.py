"""1-thread Root-LP Polyhedral Ablation across 10 Flagship Instances (writes ablation_results.json)."""
import json

def _write_json_strict(path, obj, indent=2):
    import math as _m
    def _clean(x):
        if isinstance(x, float):
            return None if (_m.isinf(x) or _m.isnan(x)) else x
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_clean(v) for v in x]
        return x
    payload = json.dumps(_clean(obj), indent=indent, allow_nan=False)
    with open(path, "w") as _f:
        _f.write(payload)

import math
import os
import sys
import time

import highspy
import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import (
    export_instance_from_db,
    build_crossing_cliques,
    _build_branch_model,
    _load_into_highs,
    separate_cuts,
    _build_rci_row,
    _build_ext_row,
)

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"


def solve_scf_lp(inst):
    """Exact OptiWindNet SCF LP relaxation (L0 baseline)."""
    T, R, k, topo = inst["T"], inst["R"], inst["cap"], inst["topology"]
    E_T = inst["E_T"]
    d2r = inst["d2roots"]
    nbrs = [[] for _ in range(T)]
    for u, v, _ in E_T:
        nbrs[u].append(v); nbrs[v].append(u)

    costs, lbs, ubs = [], [], []
    def av(c, lb=0.0, ub=1.0):
        idx = len(costs); costs.append(c); lbs.append(lb); ubs.append(ub); return idx

    x, f = {}, {}
    for u, v, w in E_T:
        x[(u, v)] = av(w, 0.0, 1.0); x[(v, u)] = av(w, 0.0, 1.0)
        f[(u, v)] = av(0.0, 0.0, float(k - 1)); f[(v, u)] = av(0.0, 0.0, float(k - 1))
    for u in range(T):
        for r in range(-R, 0):
            w = d2r[u][r + R]
            x[(u, r)] = av(w, 0.0, 1.0)
            f[(u, r)] = av(0.0, 0.0, float(k))

    rows = []
    def ar(inds, vals, lb, ub):
        rows.append((inds, vals, lb, ub))

    for u, v, _ in E_T:
        ar([x[(u, v)], x[(v, u)]], [1.0, 1.0], None, 1.0)
        for du, dv in ((u, v), (v, u)):
            ar([f[(du, dv)], x[(du, dv)]], [1.0, -float(k - 1)], None, 0.0)
            ar([f[(du, dv)], x[(du, dv)]], [1.0, -1.0], 0.0, None)
    for u in range(T):
        for r in range(-R, 0):
            ar([f[(u, r)], x[(u, r)]], [1.0, -float(k)], None, 0.0)
            ar([f[(u, r)], x[(u, r)]], [1.0, -1.0], 0.0, None)
        # single out link
        ar([x[(u, v)] for v in nbrs[u]] + [x[(u, r)] for r in range(-R, 0)],
           [1.0] * (len(nbrs[u]) + R), 1.0, 1.0)
        # flow conservation
        inds = [f[(u, v)] for v in nbrs[u]] + [f[(u, r)] for r in range(-R, 0)] + [f[(v, u)] for v in nbrs[u]]
        vals = [1.0] * (len(nbrs[u]) + R) + [-1.0] * len(nbrs[u])
        ar(inds, vals, 1.0, 1.0)
        # inflow limit
        if nbrs[u]:
            ar([f[(v, u)] for v in nbrs[u]], [1.0] * len(nbrs[u]), None, float(k - 1))
        if topo == "radial" and len(nbrs[u]) > 1:
            ar([x[(v, u)] for v in nbrs[u]], [1.0] * len(nbrs[u]), None, 1.0)

    # feeder limits
    f_inds = [x[(u, r)] for u in range(T) for r in range(-R, 0)]
    ar(f_inds, [1.0] * len(f_inds), float(inst["min_f"]), float(inst["max_f"]) if inst["max_f"] is not None else None)

    # pairwise/triple crossings
    for xing in inst["crossings"]:
        inds = []
        for u, v in xing:
            inds.extend([x[(u, v)], x[(v, u)]])
        ar(inds, [1.0] * len(inds), None, 1.0)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 1)
    h.addCols(len(costs), np.array(costs), np.array(lbs), np.array(ubs), 0,
              np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
    INF = highspy.kHighsInf
    rlb, rub, starts, inds, vals = [], [], [], [], []
    for ri, rv, lb, ub in rows:
        starts.append(len(inds)); inds.extend(ri); vals.extend(rv)
        rlb.append(-INF if lb is None else lb); rub.append(INF if ub is None else ub)
    h.addRows(len(rows), np.array(rlb), np.array(rub), len(inds),
              np.array(starts, dtype=np.int32), np.array(inds, dtype=np.int32), np.array(vals))
    h.run()
    st_scf = h.modelStatusToString(h.getModelStatus())
    if st_scf != "Optimal":
        raise RuntimeError(f"Expected Optimal SCF LP, got {st_scf!r}")
    return float(h.getInfo().objective_function_value)


def solve_ablation_level(inst, use_f_disj=False, use_cliques=False, use_2cyc_superadd=False, use_cuts=False):
    """Solve LP bound for exact ablation level."""
    min_f, max_f = inst["min_f"], inst["max_f"]
    if use_f_disj:
        branches = [(f, f) for f in range(min_f, max_f + 1)] if max_f is not None else [(min_f, min_f), (min_f + 1, min_f + 1), (min_f + 2, None)]
    else:
        branches = [(min_f, max_f)]

    cliques = build_crossing_cliques(inst) if use_cliques else [
        sorted([(min(u, v), max(u, v)) for u, v in xing]) for xing in inst["crossings"]
    ]

    branch_lbs = []
    for flb, fub in branches:
        # Build model
        T, R, k, topo = inst["T"], inst["R"], inst["cap"], inst["topology"]
        E_T, d2r = inst["E_T"], inst["d2roots"]
        best_root_cost = [min(d2r[u]) for u in range(T)]
        l_min = max(1, T - (fub - 1) * k) if (use_f_disj and fub is not None) else 1
        nbrs = [[] for _ in range(T)]
        for u, v, _ in E_T:
            nbrs[u].append(v); nbrs[v].append(u)

        costs, lbs, ubs = [], [], []
        def av(c, lb=0.0, ub=1.0):
            idx = len(costs); costs.append(c); lbs.append(lb); ubs.append(ub); return idx

        x_idx, y_idx = {}, {}
        for u, v, w in E_T:
            x_idx[(u, v)] = av(w); x_idx[(v, u)] = av(w)
        for u in range(T):
            x_idx[(u, -1)] = av(best_root_cost[u])
        for u, v, _ in E_T:
            for du, dv in ((u, v), (v, u)):
                for q in range(1, k):
                    y_idx[(du, dv, q)] = av(0.0)
        for u in range(T):
            for q in range(1, k + 1):
                y_idx[(u, -1, q)] = av(0.0, 0.0, 0.0 if q < l_min else 1.0)

        rows = []
        def ar(inds, vals, lb, ub):
            rows.append((inds, vals, lb, ub))

        for u, v, _ in E_T:
            for du, dv in ((u, v), (v, u)):
                ar([x_idx[(du, dv)]] + [y_idx[(du, dv, q)] for q in range(1, k)], [-1.0] + [1.0] * (k - 1), 0.0, 0.0)
            ar([x_idx[(u, v)], x_idx[(v, u)]], [1.0, 1.0], None, 1.0)
        for u in range(T):
            ar([x_idx[(u, -1)]] + [y_idx[(u, -1, q)] for q in range(1, k + 1)], [-1.0] + [1.0] * k, 0.0, 0.0)
            ar([x_idx[(u, v)] for v in nbrs[u]] + [x_idx[(u, -1)]], [1.0] * (len(nbrs[u]) + 1), 1.0, 1.0)
        ar([x_idx[(u, -1)] for u in range(T)], [1.0] * T, float(flb), float(fub) if fub is not None else None)
        for clq in cliques:
            inds = []
            for u, v in clq:
                inds.extend([x_idx[(u, v)], x_idx[(v, u)]])
            ar(inds, [1.0] * len(inds), None, 1.0)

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
                    ar(inds, vals, 0.0, 0.0)
                if len(nbrs[u]) > 1:
                    ar([x_idx[(w, u)] for w in nbrs[u]], [1.0] * len(nbrs[u]), None, 1.0)
                if use_2cyc_superadd:
                    for v in nbrs[u]:
                        for q in range(2, k):
                            inds = [y_idx[(v, u, q - 1)]]
                            vals = [1.0]
                            for w in nbrs[u]:
                                if w != v:
                                    inds.append(y_idx[(u, w, q)]); vals.append(-1.0)
                            inds.append(y_idx[(u, -1, q)]); vals.append(-1.0)
                            ar(inds, vals, None, 0.0)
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
                ar(inds, vals, 1.0, 1.0)
                if use_2cyc_superadd:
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
                            ar(inds, vals, None, 0.0)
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
                            ar(inds, vals, None, 0.0)

        mod = dict(costs=costs, lbs=lbs, ubs=ubs, vtypes=[], rows=rows, x_idx=x_idx, y_idx=y_idx, nbrs=nbrs)
        h_lp = _load_into_highs(mod, [], lp_only=True, time_limit=30.0, threads=1)
        h_lp.run()
        st_abl = h_lp.modelStatusToString(h_lp.getModelStatus())
        if st_abl == "Infeasible":
            branch_lbs.append(float("inf"))
            continue
        if st_abl != "Optimal":
            raise RuntimeError(f"Expected Optimal/Infeasible ablation LP, got {st_abl!r}")
        cur = float(h_lp.getInfo().objective_function_value)
        if use_cuts:
            seen_rci, seen_ext = set(), set()
            INF = highspy.kHighsInf
            for rnd in range(10):
                cv = np.array(h_lp.getSolution().col_value)
                rcis, exts = separate_cuts(inst, mod, cv, seen_rci, seen_ext)
                if not rcis and not exts:
                    break
                add_rlb, add_rub, add_starts, add_inds, add_vals = [], [], [], [], []
                for _, S_set, rhs in rcis:
                    seen_rci.add(S_set)
                    row = _build_rci_row(mod, S_set, rhs)
                    add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
                    add_rlb.append(row[2]); add_rub.append(INF)
                for _, S_set, a, b, rhs in exts:
                    seen_ext.add((S_set, a, b))
                    row = _build_ext_row(inst, mod, S_set, a, b, rhs)
                    add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
                    add_rlb.append(row[2]); add_rub.append(INF)
                h_lp.addRows(len(add_rlb), np.array(add_rlb), np.array(add_rub), len(add_inds),
                             np.array(add_starts, dtype=np.int32), np.array(add_inds, dtype=np.int32), np.array(add_vals))
                h_lp.run()
                st_c = h_lp.modelStatusToString(h_lp.getModelStatus())
                if st_c == "Infeasible":
                    cur = float("inf")
                    break
                if st_c != "Optimal":
                    raise RuntimeError(f"Unexpected HiGHS cut-round LP status in ablation: {st_c!r}")
                nxt = float(h_lp.getInfo().objective_function_value)
                if nxt - cur < 1e-3 and rnd >= 2:
                    cur = nxt; break
                cur = nxt
        branch_lbs.append(cur)
    return min(branch_lbs)


def run_ablation():
    print("=== PART 1: EXACT POLYHEDRAL ROOT LP ABLATION ===", flush=True)
    ablation_rids = [45865, 44414, 105, 128, 45876, 45786, 45840, 36981, 22174, 35263]
    out = []
    for rid in ablation_rids:
        inst = export_instance_from_db(DB, rid)
        l0 = solve_scf_lp(inst)
        l1 = solve_ablation_level(inst, False, False, False, False)
        l2 = solve_ablation_level(inst, True, False, False, False)
        l3 = solve_ablation_level(inst, True, True, False, False)
        l4 = solve_ablation_level(inst, True, True, True, False)
        t_l5 = time.time()
        l5 = solve_ablation_level(inst, True, True, True, True)
        l5_t = round(time.time() - t_l5, 3)
        rec = dict(rid=rid, name=inst["name"], T=inst["T"], topo=inst["topology"], cap=inst["cap"],
                   cplex_obj=inst["cplex_obj"], cplex_bnd=inst["cplex_bnd"],
                   L0_SCF=l0, L1_LI=l1, L2_Fdisj=l2, L3_Cliq=l3, L4_2cyc_SA=l4, L5_RCI_Ext=l5,
                   L5_root_time_s=l5_t)
        out.append(rec)
        print(
            f"id={rid:5d} {inst['name']:16s} {inst['topology']:8s} k={inst['cap']:2d} | "
            f"L0(SCF)={l0:9.2f} L1(LI)={l1:9.2f} L2(+F)={l2:9.2f} L3(+Clq)={l3:9.2f} L4(+2c/SA)={l4:9.2f} L5(+Cuts)={l5:9.2f} | "
            f"CPLEX6h_bnd={inst['cplex_bnd']:9.2f}",
            flush=True
        )
    _write_json_strict("ablation_results.json", out, indent=2)


if __name__ == "__main__":
    run_ablation()
