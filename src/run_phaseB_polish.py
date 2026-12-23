"""Phase B Closure Polish: close Anholt 4/4 (100% Danish farms!), East Anglia ONE, Dogger Bank A,
Race Bank k=7, Hornsea Two West k=6, Sheringham Shoal.1_OSS k=6/7, Seagreen k=6, Rampion k=6."""
import json
import sqlite3
import sys
import time

def _sanitize_json(o):
    import math as _m
    if isinstance(o, float): return None if (_m.isinf(o) or _m.isnan(o)) else o
    if isinstance(o, dict): return {k: _sanitize_json(v) for k, v in o.items()}
    if isinstance(o, list): return [_sanitize_json(v) for v in o]
    return o

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db, build_crossing_cliques, solve_branch
from verifier import verify_primal

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"

def fetch_target_rows():
    con = sqlite3.connect(DB)
    cur = con.cursor()
    rows = cur.execute("""
    SELECT MIN(r.id) as rep_id, n.name, t.T, ro.R, c.topology, c.capacity, c.max_feeders,
           MIN(r.objective) as best_obj, MAX(r.bound) as best_bnd, MAX(r.runtime) as max_rt,
           GROUP_CONCAT(DISTINCT m.creator) as solvers
    FROM routeset r
    JOIN nodeset n ON r.nodes_id=n.digest
    JOIN terminalset t ON n.terminals_id=t.digest
    JOIN rootset ro ON n.roots_id=ro.digest
    JOIN constraintset c ON r.constraints_id=c.digest
    JOIN method m ON r.method_id=m.digest
    WHERE n.name NOT LIKE '!%' AND r.bound IS NOT NULL
      AND c.substation_feeders IS NULL AND c.max_substation_feeders IS NULL AND c.max_substation_loads IS NULL
      AND c.max_link_length IS NULL AND c.balanced = 0
    GROUP BY r.nodes_id, r.constraints_id
    HAVING (MIN(r.objective) - MAX(r.bound)) / MIN(r.objective) > 0.005
    """).fetchall()
    con.close()
    targets = {
        ("Anholt", "radial", 9): 300.0,
        ("East Anglia ONE", "radial", 8): 240.0,
        ("Dogger Bank A", "radial", 9): 240.0,
        ("Race Bank.1_OSS", "radial", 7): 240.0,
        ("Hornsea Two West", "radial", 6): 240.0,
        ("Sheringham Shoal.1_OSS", "radial", 6): 180.0,
        ("Sheringham Shoal.1_OSS", "radial", 7): 180.0,
        ("Seagreen", "radial", 6): 180.0,
        ("Rampion", "radial", 6): 180.0,
        ("Baltic 2", "radial", 8): 180.0,
    }
    sel = []
    for r in rows:
        key = (r[1], r[4], r[5])
        if key in targets:
            sel.append((r, targets[key]))
    sel.sort(key=lambda x: (0 if x[0][1] == "Anholt" else 1, x[0][2], x[0][1], x[0][5]))
    return sel

def solve_smart_alloc(inst, time_limit=240.0, threads=4):
    """Give up to 85% of budget to F=min_f first (since secondary F branches usually prune at root LP in seconds)."""
    t0 = time.time()
    cliques = build_crossing_cliques(inst)
    min_f, max_f = inst["min_f"], inst["max_f"]
    if max_f is not None:
        branches = [(f, f) for f in range(min_f, max_f + 1)]
    else:
        branches = [(min_f, min_f), (min_f + 1, min_f + 1), (min_f + 2, None)]

    best_obj = float("inf")
    best_arcs = None
    branch_results = []
    for i, (flb, fub) in enumerate(branches):
        elapsed = time.time() - t0
        rem_total = max(10.0, time_limit - elapsed)
        rem = rem_total * 0.85 if (i == 0 and len(branches) > 1) else rem_total / max(1, len(branches) - i)
        res = solve_branch(inst, flb, fub, cliques, time_limit=rem, threads=threads,
                           cutoff_ub=best_obj if best_obj < float("inf") else None)
        branch_results.append(res)
        if res["arcs"] is not None and res["obj"] < best_obj:
            ok, rep = verify_primal(inst, res["arcs"], check_exact_geometry=True)
            if not rep["native_ok"]:
                raise RuntimeError(f"Native MILP primal failed: {rep['native_errors']}")
            best_obj = rep["cost_float"]
            best_arcs = res["arcs"]

    global_bnd = min(r["bnd"] for r in branch_results)
    gap_pct = max(0.0, (best_obj - global_bnd) / best_obj * 100.0) if best_obj < float("inf") else 100.0
    all_closed = all(r["status"] in ("Optimal", "OptimalAtRoot", "PrunedByRootDual", "Infeasible", "Objective bound", "Bound on objective reached") for r in branch_results)
    return dict(
        rid=inst["rid"], name=inst["name"], T=inst["T"], R=inst["R"],
        topology=inst["topology"], cap=inst["cap"], min_f=min_f, max_f=max_f,
        our_obj=best_obj, our_bnd=global_bnd, our_gap_pct=gap_pct,
        closed=all_closed and gap_pct < 1e-4,
        total_runtime=time.time() - t0,
        branches=[{k: v for k, v in r.items() if k not in ("arcs", "rci_witnesses", "ext_witnesses")} for r in branch_results],
        best_arcs=best_arcs,
        n_cliques=len(cliques),
    )

if __name__ == "__main__":
    sel = fetch_target_rows()
    print(f"Launching Phase B Polish: {len(sel)} instances (100% cold-start, smart F-branch budget, 4 threads)", flush=True)
    import os as _os
    out_path = "phaseB_results.jsonl"
    if _os.path.exists(out_path) and _os.path.getsize(out_path) > 0 and "--overwrite" not in sys.argv:
        raise SystemExit(f"Refusing to overwrite non-empty {out_path}; pass --overwrite to regenerate.")
    open(out_path, "w").close()
    n_closed = 0
    for idx, (row, tl) in enumerate(sel, 1):
        rep_id, name, T, R, topo, cap, mf, best_obj, best_bnd, max_rt, solvers = row
        inst = export_instance_from_db(DB, rep_id)
        res = solve_smart_alloc(inst, time_limit=tl, threads=4)
        res["tier"] = "PhaseB_Polish"
        res["pub_best_obj"] = float(best_obj)
        res["pub_best_bnd"] = float(best_bnd)
        res["pub_max_rt"] = float(max_rt)
        res["pub_solvers"] = solvers
        res["separator_version"] = "post_fix_v2"
        res["pub_gap_pct"] = (best_obj - best_bnd) / best_obj * 100.0
        res["instance_sha256"] = inst["sha256"]
        if res["best_arcs"] is not None:
            ok, vrep = verify_primal(inst, res["best_arcs"], check_exact_geometry=True)
            if not vrep["native_ok"]:
                raise RuntimeError(f"Native MILP verification failed for {name}: {vrep['native_errors']}")
            res["verified_primal"] = vrep
        else:
            res["verified_primal"] = None
        if res["closed"]:
            n_closed += 1
        with open(out_path, "a") as f:
            f.write(json.dumps(_sanitize_json(res), allow_nan=False) + "\n")
        tag = "CLOSED 0.00%!" if res["closed"] else f"gap={res['our_gap_pct']:.2f}%"
        d_obj = best_obj - res["our_obj"] if res["our_obj"] < float("inf") else float("-inf")
        print(
            f"[{idx:2d}/{len(sel)}] id={rep_id:5d} {name:22s} T={T:3d} {topo:6s} k={cap:2d} | "
            f"PUB({max_rt:6.0f}s): {best_obj:9.2f}/{best_bnd:9.2f} ({res['pub_gap_pct']:4.2f}%) | "
            f"OURS({res['total_runtime']:5.1f}s): {res['our_obj']:9.2f}/{res['our_bnd']:9.2f} [{tag}] dObj={d_obj:+7.2f}",
            flush=True
        )
    print(f"\nPHASE B DONE: CLOSED={n_closed}/{len(sel)}", flush=True)
