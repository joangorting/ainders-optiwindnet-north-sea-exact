"""Phase A Flagship Real Danish & North Sea Offshore Wind Benchmark Suite (100% Cold-Start)."""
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
from polyhedral_solver import export_instance_from_db, solve_instance
from verifier import verify_primal

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"

def fetch_dedup_open():
    con = sqlite3.connect(DB)
    cur = con.cursor()
    rows = cur.execute("""
    SELECT MIN(r.id) as rep_id, n.name, t.T, ro.R, c.topology, c.capacity, c.max_feeders,
           MIN(r.objective) as best_obj, MAX(r.bound) as best_bnd, MAX(r.runtime) as max_rt,
           GROUP_CONCAT(DISTINCT m.creator) as solvers, COUNT(*) as n_runs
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
    ORDER BY t.T ASC, n.name ASC, c.topology ASC, c.capacity ASC
    """).fetchall()
    con.close()
    return rows

def select_suite(rows):
    all_open_farms = {
        # Tier A1: 100% of ALL open Danish farms
        "Horns Rev 1", "Rødsand 2", "Anholt",
        # Tier A2: 100% of ALL open instances on 12 North Sea / Baltic / UK / Ørsted farms
        "Tréport", "Inch Cape", "Northwind", "Laoting Bodhi Island", "Baltic 2",
        "Race Bank.1_OSS", "Dogger Bank A", "Meerwind", "Moray East.1_OSS",
        "Sofia", "East Anglia ONE", "Greater Gabbard Inner",
        # Plus Hornsea One (R=3, 1 open)
        "Hornsea One",
    }
    selected = []
    # Tier A1 first (Danish)
    for r in rows:
        if r[1] in {"Horns Rev 1", "Rødsand 2", "Anholt"}:
            tl = 240.0 if (r[1] == "Anholt" and r[5] == 9) else 120.0
            selected.append((r, "A1_Danish", tl))
    # Tier A2 next
    for r in rows:
        if r[1] in all_open_farms and r[1] not in {"Horns Rev 1", "Rødsand 2", "Anholt"}:
            selected.append((r, "A2_NorthSea_Complete", 120.0))
    # Tier A3 hard flagship showcase
    a3_filter = {
        ("Belwind", "radial", 6), ("Belwind", "radial", 7), ("Belwind", "radial", 8), ("Belwind", "radial", 9),
        ("Belwind", "radial", 10),
        ("Belwind", "branched", 6), ("Belwind", "branched", 9), ("Belwind", "branched", 11), ("Belwind", "branched", 12),
        ("Amrumbank West", "radial", 6), ("Amrumbank West", "radial", 7), ("Amrumbank West", "radial", 8),
        ("Amrumbank West", "radial", 9), ("Amrumbank West", "radial", 10), ("Amrumbank West", "branched", 9),
        ("Amrumbank West", "branched", 11),
        ("West of Duddon Sands", "radial", 6), ("West of Duddon Sands", "radial", 7),
        ("Hornsea Two West", "radial", 6), ("Hornsea Two West", "radial", 7),
        ("Borssele", "branched", 9), ("Borssele", "branched", 10), ("Borssele", "branched", 11),
    }
    for r in rows:
        if (r[1], r[4], r[5]) in a3_filter:
            tl = 180.0 if r[1] in ("Belwind", "Amrumbank West") and r[4] == "radial" and r[5] in (6, 7) else 120.0
            selected.append((r, "A3_Hard_Flagships", tl))
    return selected

if __name__ == "__main__":
    rows = fetch_dedup_open()
    suite = select_suite(rows)
    print(f"Launching Phase A Suite: {len(suite)} distinct real open offshore wind instances (cold-start, 4 threads)", flush=True)
    import os as _os
    out_path = "phaseA_results.jsonl"
    if _os.path.exists(out_path) and _os.path.getsize(out_path) > 0 and "--overwrite" not in sys.argv:
        raise SystemExit(f"Refusing to overwrite non-empty {out_path}; pass --overwrite to regenerate.")
    open(out_path, "w").close()
    n_closed = 0
    n_beat_primal = 0
    n_beat_dual = 0
    for idx, (row, tier, tl) in enumerate(suite, 1):
        rep_id, name, T, R, topo, cap, mf, best_obj, best_bnd, max_rt, solvers, n_runs = row
        inst = export_instance_from_db(DB, rep_id)
        res = solve_instance(inst, time_limit=tl, threads=4)
        # Override baseline with deduplicated best-of-CPLEX/Gurobi
        res["tier"] = tier
        res["pub_best_obj"] = float(best_obj)
        res["pub_best_bnd"] = float(best_bnd)
        res["pub_max_rt"] = float(max_rt)
        res["pub_solvers"] = solvers
        res["separator_version"] = "post_fix_v2"
        res["pub_gap_pct"] = (best_obj - best_bnd) / best_obj * 100.0
        res["instance_sha256"] = inst["sha256"]
        # Re-verify best_arcs independently
        if res["best_arcs"] is not None:
            ok, vrep = verify_primal(inst, res["best_arcs"], check_exact_geometry=True)
            if not vrep["native_ok"]:
                raise RuntimeError(f"Native MILP verification failed for {name}: {vrep['native_errors']}")
            res["verified_primal"] = vrep
        else:
            res["verified_primal"] = None

        if res["closed"]:
            n_closed += 1
        if res["our_obj"] < best_obj - 1e-4:
            n_beat_primal += 1
        if res["our_bnd"] > best_bnd + 1e-4:
            n_beat_dual += 1

        with open(out_path, "a") as f:
            f.write(json.dumps(_sanitize_json(res), allow_nan=False) + "\n")

        tag = "CLOSED 0.00%!" if res["closed"] else f"gap={res['our_gap_pct']:.2f}%"
        d_obj = best_obj - res["our_obj"] if res["our_obj"] < float("inf") else float("-inf")
        print(
            f"[{idx:2d}/{len(suite)}] {tier:20s} | id={rep_id:5d} {name:22s} T={T:3d} R={R} {topo:8s} k={cap:2d} | "
            f"PUB({max_rt:6.0f}s): {best_obj:9.2f}/{best_bnd:9.2f} ({res['pub_gap_pct']:4.2f}%) | "
            f"OURS({res['total_runtime']:5.1f}s): {res['our_obj']:9.2f}/{res['our_bnd']:9.2f} [{tag}] dObj={d_obj:+7.2f}",
            flush=True
        )
    print(f"\nPHASE A DONE: CLOSED={n_closed}/{len(suite)} | Beat Primal={n_beat_primal} | Beat Dual={n_beat_dual}", flush=True)
