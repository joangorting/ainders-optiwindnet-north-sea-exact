import os
"""Verify exact root-LP equivalence between our standalone HiGHS SCF baseline and native OptiWindNet."""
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
import sys
import highspy
import numpy as np
from optiwindnet.MILP.highs import make_min_length_model
from optiwindnet.constraints import NetworkConstraints, _resolved
from optiwindnet.types import Topology, FeederRoute

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db
from run_ablation_and_certs import solve_scf_lp
from run_r2_evidence import build_L_and_PA

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
ablation_rids = [45865, 44414, 105, 128, 45876, 45786, 45840, 36981, 22174, 35263]
log = []
max_diff = 0.0
for rid in ablation_rids:
    inst = export_instance_from_db(DB, rid)
    our_lp = solve_scf_lp(inst)
    L, P, A, topo, cap = build_L_and_PA(rid)
    mf = None if inst["max_f"] is None else int(inst["max_f"])
    nc = NetworkConstraints(
        topology=Topology.RADIAL if topo == "radial" else Topology.BRANCHED,
        feeder_route=FeederRoute.SEGMENTED,
        capacity=cap,
        max_feeders=mf,
        balanced=False,
    )
    bounds = _resolved(A, nc)
    m, _ = make_min_length_model(A, bounds)
    # Relax integrality to LP
    n = m.getNumCol()
    m.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kContinuous] * n))
    m.silent()
    m.setOptionValue("threads", 1)
    m.run()
    st_nat = m.modelStatusToString(m.getModelStatus())
    if st_nat != "Optimal":
        raise RuntimeError(f"Expected Optimal native SCF LP for rid={rid}, got {st_nat!r}")
    nat_lp = float(m.getInfo().objective_function_value)
    diff = abs(our_lp - nat_lp)
    max_diff = max(max_diff, diff)
    rec = dict(rid=rid, name=inst["name"], topo=topo, cap=cap, standalone_scf_lp=our_lp, native_optiwindnet_lp=nat_lp, abs_diff_m=diff)
    log.append(rec)
    print(f"  id={rid:5d} {inst['name']:18s} {topo:8s} k={cap:2d} | standalone={our_lp:12.6f} native={nat_lp:12.6f} | diff={diff:.3e} m")
from verify_certificate import _load_json_strict as _strict_load_json

if "--write" in sys.argv[1:]:
    _write_json_strict("scf_match_log.json", {"max_abs_diff_m": max_diff, "records": log}, indent=2)
else:
    if not os.path.exists("scf_match_log.json"):
        raise RuntimeError("Read-only check: required archive scf_match_log.json is missing (pass --write to generate)")
    archived = _strict_load_json("scf_match_log.json")
    arch_max = archived.get("max_abs_diff_m")
    if not (isinstance(arch_max, (int, float)) and not isinstance(arch_max, bool) and math.isfinite(arch_max)):
        raise RuntimeError("Read-only check: scf_match_log.json max_abs_diff_m missing or non-finite")
    if arch_max < 0.0 or arch_max >= 1e-7 or abs(arch_max - max_diff) > 1e-7:
        raise RuntimeError(f"Read-only check: scf_match_log.json max_abs_diff_m invalid or mismatch ({arch_max} vs {max_diff})")
    arch_recs = archived.get("records")
    if not isinstance(arch_recs, list) or [r.get("rid") for r in arch_recs] != [r["rid"] for r in log]:
        raise RuntimeError("Read-only check: archived scf_match_log.json rid list mismatch")
    for ar, lr in zip(arch_recs, log):
        for fld in ("name", "topo", "cap"):
            if ar.get(fld) != lr[fld]:
                raise RuntimeError(f"Read-only check: scf_match_log.json {fld} mismatch on rid={lr['rid']}")
        for fld in ("standalone_scf_lp", "native_optiwindnet_lp", "abs_diff_m"):
            v = ar.get(fld)
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)):
                raise RuntimeError(f"Read-only check: scf_match_log.json {fld} non-finite on rid={lr['rid']}")
            if (fld == "abs_diff_m" and v < 0.0) or abs(v - lr[fld]) > 1e-7:
                raise RuntimeError(f"Read-only check: scf_match_log.json {fld} mismatch on rid={lr['rid']} ({v} vs {lr[fld]})")
        if abs(ar["abs_diff_m"] - abs(ar["standalone_scf_lp"] - ar["native_optiwindnet_lp"])) > 1e-10:
            raise RuntimeError(f"Read-only check: scf_match_log.json inconsistent abs_diff_m on rid={lr['rid']}")
    if abs(arch_max - max(r["abs_diff_m"] for r in arch_recs)) > 1e-12:
        raise RuntimeError("Read-only check: scf_match_log.json max_abs_diff_m != max(records.abs_diff_m)")
if max_diff >= 1e-7:
    raise RuntimeError(f"SCF mismatch: {max_diff}")
print(f"[PASS] All 10/10 SCF root LPs match native OptiWindNet within max_diff={max_diff:.3e} m (< 1e-7 m)!")
