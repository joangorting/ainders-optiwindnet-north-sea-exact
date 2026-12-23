"""PathFinder post-detour crossing-free physical cable length validation & full-database cross-check
(plus shared solve_scf_mip_controlled helper imported by run_controlled_scf.py)."""
import io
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
import sqlite3
import subprocess
import sys
import time

import highspy
import networkx as nx
import numpy as np
from optiwindnet.mesh import make_planar_embedding
from optiwindnet.pathfinding import PathFinder
from optiwindnet.interarraylib import calcload
from optiwindnet.converting import G_from_S
from optiwindnet.validating import validate_routeset

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db
from merge_and_plot import load_merged_by_rid
from run_ablation_and_certs import solve_scf_lp, solve_ablation_level
from certify import generate_certificate
from verify_certificate import verify_certificate_file, canonical_sha256

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"


def build_L_and_PA(rid):
    con = sqlite3.connect(DB)
    row = con.execute("""
        SELECT n.name, t.T, t.coords, ro.R, ro.coords, b.B, b.coords, b.constraint_groups, b.constraint_vertices,
               c.topology, c.capacity
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN terminalset t ON n.terminals_id=t.digest
        JOIN rootset ro ON n.roots_id=ro.digest
        LEFT JOIN boundaryset b ON n.boundaries_id=b.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        WHERE r.id=?
    """, (rid,)).fetchone()
    con.close()
    name, T, tcoords, R, rcoords, B, bcoords, cgroups, cverts, topo, cap = row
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
    P, A = make_planar_embedding(L)
    return L, P, A, topo, cap


def compute_post_detour(rid, arcs):
    """Run OptiWindNet's exact G_from_S + PathFinder on our directed arcs and validate zero physical crossings."""
    L, P, A, topo, cap = build_L_and_PA(rid)
    T, R = A.graph["T"], A.graph["R"]
    S = nx.DiGraph(T=T, R=R, capacity=cap, topology=topo, has_loads=False)
    S.add_nodes_from(range(T), kind="wtg")
    S.add_nodes_from(range(-R, 0), kind="oss")
    for u, v in arcs:
        S.add_edge(int(u), int(v))
    calcload(S)
    G_pre = G_from_S(S, A)
    G = PathFinder(G_pre, planar=P, A=A, allow_root_change=True).create_detours()
    total_len = float(G.size(weight="length"))
    D = int(G.graph.get("D", 0))
    val_errors = list(validate_routeset(G))
    return total_len, D, val_errors


def solve_scf_mip_controlled(inst, time_limit=120.0, threads=4):
    """Exact original OptiWindNet SCF MIP solved by HiGHS 1.16.1 on studio64 (4 threads, cold start)."""
    t0 = time.time()
    T, R, k, topo = inst["T"], inst["R"], inst["cap"], inst["topology"]
    E_T = inst["E_T"]
    d2r = inst["d2roots"]
    nbrs = [[] for _ in range(T)]
    for u, v, _ in E_T:
        nbrs[u].append(v); nbrs[v].append(u)

    costs, lbs, ubs, vtypes = [], [], [], []
    def av(c, lb=0.0, ub=1.0, is_int=True):
        idx = len(costs); costs.append(c); lbs.append(lb); ubs.append(ub)
        vtypes.append(highspy.HighsVarType.kInteger if is_int else highspy.HighsVarType.kContinuous)
        return idx

    x, f = {}, {}
    for u, v, w in E_T:
        x[(u, v)] = av(w, 0.0, 1.0, True); x[(v, u)] = av(w, 0.0, 1.0, True)
        f[(u, v)] = av(0.0, 0.0, float(k - 1), False); f[(v, u)] = av(0.0, 0.0, float(k - 1), False)
    for u in range(T):
        for r in range(-R, 0):
            w = d2r[u][r + R]
            x[(u, r)] = av(w, 0.0, 1.0, True)
            f[(u, r)] = av(0.0, 0.0, float(k), False)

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
        ar([x[(u, v)] for v in nbrs[u]] + [x[(u, r)] for r in range(-R, 0)],
           [1.0] * (len(nbrs[u]) + R), 1.0, 1.0)
        inds = [f[(u, v)] for v in nbrs[u]] + [f[(u, r)] for r in range(-R, 0)] + [f[(v, u)] for v in nbrs[u]]
        vals = [1.0] * (len(nbrs[u]) + R) + [-1.0] * len(nbrs[u])
        ar(inds, vals, 1.0, 1.0)
        if nbrs[u]:
            ar([f[(v, u)] for v in nbrs[u]], [1.0] * len(nbrs[u]), None, float(k - 1))
        if topo == "radial" and len(nbrs[u]) > 1:
            ar([x[(v, u)] for v in nbrs[u]], [1.0] * len(nbrs[u]), None, 1.0)

    f_inds = [x[(u, r)] for u in range(T) for r in range(-R, 0)]
    ar(f_inds, [1.0] * len(f_inds), float(inst["min_f"]), float(inst["max_f"]) if inst["max_f"] is not None else None)
    for xing in inst["crossings"]:
        inds = []
        for u, v in xing:
            inds.extend([x[(u, v)], x[(v, u)]])
        ar(inds, [1.0] * len(inds), None, 1.0)

    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-6)
    nvars = len(costs)
    h.addCols(nvars, np.array(costs), np.array(lbs), np.array(ubs), 0,
              np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
    h.changeColsIntegrality(nvars, np.arange(nvars, dtype=np.int32), np.array(vtypes))
    INF = highspy.kHighsInf
    rlb, rub, starts, inds, vals = [], [], [], [], []
    for ri, rv, lb, ub in rows:
        starts.append(len(inds)); inds.extend(ri); vals.extend(rv)
        rlb.append(-INF if lb is None else lb); rub.append(INF if ub is None else ub)
    h.addRows(len(rows), np.array(rlb), np.array(rub), len(inds),
              np.array(starts, dtype=np.int32), np.array(inds, dtype=np.int32), np.array(vals))
    h.run()
    dt = time.time() - t0
    info = h.getInfo()
    st = h.modelStatusToString(h.getModelStatus())
    if st not in ("Optimal", "Time limit reached"):
        raise RuntimeError(f"Unexpected HiGHS status in solve_scf_mip_controlled: {st!r}")
    obj = float(info.objective_function_value) if int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible) else None
    bnd = float(info.mip_dual_bound) if info.mip_dual_bound < 1e20 else 0.0
    gap = (obj - bnd) / obj * 100.0 if (obj is not None and obj > 0) else 100.0
    return dict(status=st, obj=obj, bnd=bnd, gap_pct=gap, runtime=dt, nodes=int(info.mip_node_count))


def main():
    print("=== 1. HARDWARE PROBE ===", flush=True)
    hw = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string", "hw.ncpu", "hw.memsize"]).decode().splitlines()
    print(f"CPU={hw[0]}, Cores={hw[1]}, RAM_GB={int(hw[2])/(1024**3):.1f}", flush=True)

    merged = load_merged_by_rid()

    print("\n=== 2. POST-DETOUR PATHFINDER + FULL DB CROSS-CHECK (ALL 8 IMPROVED OBJECTIVES + ALL 30 CLOSED) ===", flush=True)
    con = sqlite3.connect(DB)
    cur = con.cursor()
    detour_report = []
    for rid in sorted(merged.keys()):
        r = merged[rid]
        is_imp = (r["our_obj"] is not None and r["our_obj"] < r["pub_best_obj"] - 1e-4)
        if not (r["closed"] or is_imp):
            continue
        # Query ALL rows in DB for same (nodes_id, capacity) across ALL solvers & topologies!
        nid = cur.execute("SELECT nodes_id FROM routeset WHERE id=?", (rid,)).fetchone()[0]
        cap = r["cap"]
        topo = r["topology"]
        # Same topology, ALL solvers (including HGS/LKH)
        same_topo_all = cur.execute("""
            SELECT MIN(r.length), MIN(COALESCE(r.objective, r.length)), GROUP_CONCAT(DISTINCT m.creator)
            FROM routeset r
            JOIN constraintset c ON r.constraints_id=c.digest
            JOIN method m ON r.method_id=m.digest
            WHERE r.nodes_id=? AND c.capacity=? AND c.topology=?
        """, (nid, cap, topo)).fetchone()
        # ANY topology (radial or branched), ALL solvers
        any_topo_all = cur.execute("""
            SELECT MIN(r.length), MIN(COALESCE(r.objective, r.length)), GROUP_CONCAT(DISTINCT c.topology || ':' || m.creator)
            FROM routeset r
            JOIN constraintset c ON r.constraints_id=c.digest
            JOIN method m ON r.method_id=m.digest
            WHERE r.nodes_id=? AND c.capacity=?
        """, (nid, cap)).fetchone()
        # Same exact instance (same nodes_id, constraints_id) best published post-detour length
        cid = cur.execute("SELECT constraints_id FROM routeset WHERE id=?", (rid,)).fetchone()[0]
        pub_exact_len = cur.execute("""
            SELECT MIN(r.length) FROM routeset r WHERE r.nodes_id=? AND r.constraints_id=? AND r.bound IS NOT NULL
        """, (nid, cid)).fetchone()[0]

        our_post_len, our_D, val_errs = compute_post_detour(rid, r["best_arcs"])
        rec = dict(
            rid=rid, name=r["name"], T=r["T"], topology=topo, cap=cap, closed=r["closed"],
            pub_exact_obj=r["pub_best_obj"], our_obj=r["our_obj"], d_obj=r["pub_best_obj"] - r["our_obj"],
            pub_exact_len=float(pub_exact_len), our_post_len=our_post_len, d_post_len=float(pub_exact_len) - our_post_len,
            our_D=our_D, val_errors=len(val_errs),
            db_same_topo_min_len=float(same_topo_all[0]), db_any_topo_min_len=float(any_topo_all[0]),
            db_same_topo_min_obj=float(same_topo_all[1]), db_any_topo_min_obj=float(any_topo_all[1]),
        )
        detour_report.append(rec)
        if is_imp or len(val_errs) > 0:
            print(
                f"  id={rid:5d} {r['name']:22s} {topo:8s} k={cap:2d} | "
                f"Obj: pub={r['pub_best_obj']:9.2f} ours={r['our_obj']:9.2f} (d={rec['d_obj']:+7.2f}) | "
                f"PostDetourLen: pub={pub_exact_len:9.2f} ours={our_post_len:9.2f} (d={rec['d_post_len']:+7.2f}, D={our_D}, val_err={len(val_errs)}) | "
                f"DB_all_same_topo_minLen={same_topo_all[0]:9.2f} DB_any_topo_minLen={any_topo_all[0]:9.2f}",
                flush=True
            )
    con.close()
    _write_json_strict("detour_and_db_check.json", detour_report, indent=2)
    n_val_ok = sum(1 for x in detour_report if x["val_errors"] == 0)
    print(f"PathFinder validate_routeset passed: {n_val_ok}/{len(detour_report)}!", flush=True)


if __name__ == "__main__":
    main()
