"""Controlled Same-Hardware, Same-Solver (HiGHS 1.16.1, 4 threads, cold start, 120s)
Baseline on the exact original OptiWindNet Single-Commodity Flow (SCF) MILP."""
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

import sys
import time
import highspy
import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db
from run_r2_evidence import solve_scf_mip_controlled

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
summary = json.load(open("merged_summary.json"))
by_rid = {r["rid"]: r for r in summary["records"]}
abl = {a["rid"]: a for a in json.load(open("ablation_results.json"))}

ablation_rids = [45865, 44414, 105, 128, 45876, 45786, 45840, 36981, 22174, 35263]
results = []
print("Running Controlled Same-Hardware HiGHS 1.16.1 SCF Baseline (4 threads, 120s cold start):", flush=True)
for rid in ablation_rids:
    inst = export_instance_from_db(DB, rid)
    scf_res = solve_scf_mip_controlled(inst, time_limit=120.0, threads=4)
    ours = by_rid[rid]
    rec = dict(
        rid=rid, name=inst["name"], T=inst["T"], topo=inst["topology"], cap=inst["cap"],
        scf_highs_status=scf_res["status"],
        scf_highs_obj=scf_res["obj"],
        scf_highs_bnd=scf_res["bnd"],
        scf_highs_gap_pct=scf_res["gap_pct"],
        scf_highs_rt=scf_res["runtime"],
        scf_highs_nodes=scf_res["nodes"],
        ours_obj=ours["our_obj"],
        ours_bnd=ours["our_bnd"],
        ours_gap_pct=ours["our_gap_pct"],
        ours_rt=ours["total_runtime"],
        ours_closed=ours["closed"],
        cplex_obj=ours["pub_best_obj"],
        cplex_bnd=ours["pub_best_bnd"],
        cplex_gap_pct=ours["pub_gap_pct"],
        l5_root_time_s=abl[rid].get("L5_root_time_s"),
    )
    results.append(rec)
    print(
        f"  id={rid:5d} {inst['name']:16s} {inst['topology']:8s} k={inst['cap']:2d} | "
        f"SCF-HiGHS(120s): obj={(f'{scf_res["obj"]:9.2f}' if scf_res['obj'] is not None else '     None')} bnd={scf_res['bnd']:9.2f} gap={scf_res['gap_pct']:5.2f}% ({scf_res['status']}, {scf_res['nodes']} nds) | "
        f"OURS-HiGHS({ours['total_runtime']:5.1f}s): obj={(f'{ours["our_obj"]:9.2f}' if ours['our_obj'] is not None else '     None')} bnd={ours['our_bnd']:9.2f} gap={(f'{ours["our_gap_pct"]:5.2f}%' if ours['our_gap_pct'] is not None else '  None')}",
        flush=True
    )
_write_json_strict("controlled_scf_baseline.json", results, indent=2)
print("Saved controlled_scf_baseline.json!", flush=True)
