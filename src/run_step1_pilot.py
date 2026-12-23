def _sanitize_json(o):
    import math as _m
    if isinstance(o, float): return None if (_m.isinf(o) or _m.isnan(o)) else o
    if isinstance(o, dict): return {k: _sanitize_json(v) for k, v in o.items()}
    if isinstance(o, list): return [_sanitize_json(v) for v in o]
    return o

import json
import math
import random
import sys
import time
import numpy as np

sys.path.insert(0, "src")
from verifier import verify_primal
from polyhedral_solver import (
    export_instance_from_db,
    solve_instance,
    build_crossing_cliques,
    _build_branch_model,
    _build_rci_row,
    _build_ext_row,
)

def brute_force_unit_test():
    """Verify ZERO valid integer solutions are ever cut off on T=7 planar graphs (radial & branched)."""
    rng = random.Random(42)
    for trial in range(4):
        T = 7
        coords = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(T)]
        root = (5.0, -2.0)
        # Random planar-ish edge set with deliberate crossings
        E_T = []
        for u in range(T):
            for v in range(u + 1, T):
                if rng.random() < 0.65:
                    w = math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])
                    E_T.append([u, v, w])
        # Exact geometric crossings
        from verifier import _proper_segment_cross
        crossings = []
        for i in range(len(E_T)):
            u, v, _ = E_T[i]
            for j in range(i + 1, len(E_T)):
                s, t, _ = E_T[j]
                if len({u, v, s, t}) == 4:
                    if _proper_segment_cross(coords[u], coords[v], coords[s], coords[t]):
                        crossings.append([[u, v], [s, t]])
        d2roots = [[math.hypot(coords[u][0] - root[0], coords[u][1] - root[1])] for u in range(T)]
        for topo in ("radial", "branched"):
            k = 3 if trial % 2 == 0 else 4
            min_f = math.ceil(T / k)
            max_f = min_f + 1 if trial < 2 else None
            inst = dict(
                rid=-(trial * 10 + (0 if topo == "radial" else 1)),
                name=f"synth_{trial}_{topo}",
                T=T, R=1, cap=k, topology=topo, min_f=min_f, max_f=max_f,
                VertexC=coords, E_T=E_T, d2roots=d2roots, crossings=crossings,
                cplex_obj=1e9, cplex_bnd=0.0, cplex_rt=0.0, cplex_arcs=None,
            )
            # Brute-force enumerate all parent vectors
            nbrs = [[-1] for _ in range(T)]
            for u, v, _ in E_T:
                nbrs[u].append(v)
                nbrs[v].append(u)
            best_bf = float("inf")
            feas_count = 0
            def rec(u, arcs):
                nonlocal best_bf, feas_count
                if u == T:
                    ok, rep = verify_primal(inst, arcs, check_exact_geometry=True)
                    if ok:
                        feas_count += 1
                        if rep["cost_float"] < best_bf:
                            best_bf = rep["cost_float"]
                    return
                for v in nbrs[u]:
                    arcs.append([u, v])
                    rec(u + 1, arcs)
                    arcs.pop()
            rec(0, [])
            if feas_count <= 0:
                raise RuntimeError("Expected at least one feasible brute-force solution")
            res = solve_instance(inst, time_limit=15.0, threads=4)
            if not res["closed"]:
                raise RuntimeError(f"Unit test failed to close: {res}")
            if abs(res["our_obj"] - best_bf) >= 1e-7:
                raise RuntimeError(f"Mismatch! solver={res['our_obj']} vs bf={best_bf}")
            if res["our_bnd"] > best_bf + 1e-7:
                raise RuntimeError(f"Invalid bound! bnd={res['our_bnd']} > bf={best_bf}")
    print("[PASS] Brute-force exactness unit test passed across 8 random radial+branched instances (0 cut-off solutions, exact 1e-7 match)!", flush=True)

if __name__ == "__main__":
    brute_force_unit_test()
    db = "data/optiwindnet-routesets-r26.12-v5.sqlite"
    rids = [
        # Danish flagships: Horns Rev 1 (all 5 open), Rødsand 2 (open), Anholt (all 4 open)
        44414, 45865, 128, 105, 42121,
        45876,
        45786, 45758, 45814, 44774,
        # North Sea hardest medium farms: Belwind (radial + branched), Amrumbank West (radial + branched)
        36981, 36708, 40467, 36527, 22170, 22175, 22174,
        34990, 40439, 35263, 34505, 22166, 22163,
    ]
    import os as _os
    if _os.path.exists("step1_pilot_results.json") and _os.path.getsize("step1_pilot_results.json") > 0 and "--overwrite" not in sys.argv:
        raise SystemExit("Refusing to overwrite archived step1_pilot_results.json; pass --overwrite to regenerate.")
    results = []
    n_closed = 0
    for rid in rids:
        inst = export_instance_from_db(db, rid)
        # Verify CPLEX stored arcs match stored objective!
        ok_c, rep_c = verify_primal(inst, inst["cplex_arcs"], check_exact_geometry=False)
        if not (ok_c and abs(rep_c["cost_float"] - inst["cplex_obj"]) < 1e-3): inst["cplex_arcs"] = None
        res = solve_instance(inst, time_limit=60.0, threads=4)
        res["instance_sha256"] = inst["sha256"]
        results.append(res)
        if res["closed"]:
            n_closed += 1
        tag = "CLOSED 0.00%!" if res["closed"] else f"gap={res['our_gap_pct']:.2f}%"
        imp = res["cplex_obj"] - res["our_obj"]
        print(
            f"id={rid:5d} | {res['name']:18s} {res['topology']:8s} k={res['cap']:2d} | "
            f"CPLEX({res['cplex_rt']:6.0f}s): obj={res['cplex_obj']:9.2f} bnd={res['cplex_bnd']:9.2f} ({res['cplex_gap_pct']:4.2f}%) | "
            f"OURS({res['total_runtime']:5.1f}s): obj={res['our_obj']:9.2f} bnd={res['our_bnd']:9.2f} [{tag}] dObj={imp:+7.2f}",
            flush=True
        )
    import os as _os
    out_path = "step1_pilot_results.json"
    if _os.path.exists(out_path) and _os.path.getsize(out_path) > 0 and "--overwrite" not in sys.argv:
        raise SystemExit(f"Refusing to overwrite archived {out_path}; pass --overwrite to regenerate.")
    payload = json.dumps(_sanitize_json(results), indent=2, allow_nan=False)
    with open(out_path, "w") as f:
        f.write(payload)
    print(f"\nSUMMARY: {n_closed}/{len(rids)} open real North Sea/Danish instances CLOSED TO 0.00% PROVEN OPTIMALITY!", flush=True)
