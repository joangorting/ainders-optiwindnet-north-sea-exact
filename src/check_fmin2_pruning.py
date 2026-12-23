import math
import os
"""Verify which of the 28 closed radial instances have F >= F_min + 2 already pruned by the root LP bound."""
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

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db, build_crossing_cliques, _build_branch_model, _load_into_highs
from verifier import verify_safe_dual_lp, fraction_to_float_down

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"


def main():
    from verify_certificate import _load_json_strict
    ms = _load_json_strict("merged_summary.json")
    closed_rad = [r for r in ms["records"] if r["closed"] and r["topology"] == "radial"]
    if len(closed_rad) != 28:
        raise RuntimeError(f"Expected 28 closed radial instances in merged_summary.json, got {len(closed_rad)}")
    results = []
    pruned = []
    unpruned = []
    for r in closed_rad:
        rid = r["rid"]
        opt = r["our_obj"]
        inst_name = r["name"]
        inst_cap = r["cap"]
        inst = export_instance_from_db(DB, rid)
        cliques = build_crossing_cliques(inst)
        flb = inst["min_f"] + 2
        fub = inst["T"]
        mod = _build_branch_model(inst, flb, fub, cliques, lp_only=True)
        h = _load_into_highs(mod, [], lp_only=True, time_limit=30.0, threads=1)
        h.run()
        st_fm = h.modelStatusToString(h.getModelStatus())
        if st_fm != "Optimal":
            raise RuntimeError(f"Expected Optimal LP in check_fmin2_pruning for rid={rid}, got {st_fm!r}")
        sol = h.getSolution()
        lp_lb = float(h.getInfo().objective_function_value)
        safe_lb = fraction_to_float_down(verify_safe_dual_lp(
            mod["costs"], mod["rows"], mod["lbs"], mod["ubs"], sol.row_dual
        ))
        is_pruned = (safe_lb >= opt - 1e-4)
        rec = {
            "rid": rid,
            "name": inst_name,
            "T": r["T"],
            "cap": inst_cap,
            "min_f": inst["min_f"],
            "max_f_db": inst["max_f"],
            "opt_obj": opt,
            "f_ge_min2_lp_lb": lp_lb,
            "f_ge_min2_safe_lb": safe_lb,
            "pruned_at_root": is_pruned,
            "margin_m": safe_lb - opt,
        }
        results.append(rec)
        if is_pruned:
            pruned.append(rid)
        else:
            unpruned.append(rid)
        status = "PRUNED" if is_pruned else "NOT_PRUNED_BY_BASE_LP"
        print(f"rid={rid:5d} {inst_name:24s} k={inst_cap} opt={opt:10.2f} safe_lb(F>={flb})={safe_lb:10.2f} -> {status}", flush=True)
    out = {
        "n_closed_radial": len(closed_rad),
        "n_pruned_f_ge_min2": len(pruned),
        "n_not_pruned_by_base_lp": len(unpruned),
        "pruned_rids": pruned,
        "not_pruned_by_base_lp_rids": unpruned,
        "records": results,
    }
    if "--write" in sys.argv[1:]:
        _write_json_strict("fmin2_pruning_check.json", out, indent=2)
    else:
        if not os.path.exists("fmin2_pruning_check.json"):
            raise RuntimeError("Read-only check: required archive fmin2_pruning_check.json is missing (pass --write to generate)")
        from verify_certificate import _load_json_strict
        archived = _load_json_strict("fmin2_pruning_check.json")
        for ak in ("n_closed_radial", "n_pruned_f_ge_min2", "n_not_pruned_by_base_lp", "pruned_rids", "not_pruned_by_base_lp_rids"):
            if archived.get(ak) != out[ak]:
                raise RuntimeError(f"Read-only check: fmin2_pruning_check.json {ak} mismatch ({archived.get(ak)} vs {out[ak]})")
        arch_recs = archived.get("records")
        if not isinstance(arch_recs, list) or [x.get("rid") for x in arch_recs] != [x["rid"] for x in results]:
            raise RuntimeError("Read-only check: archived fmin2_pruning_check.json record IDs mismatch")
        for ar, lr in zip(arch_recs, results):
            for fld in ("name", "T", "cap", "min_f", "max_f_db", "pruned_at_root"):
                if ar.get(fld) != lr[fld]:
                    raise RuntimeError(f"Read-only check: fmin2_pruning_check.json {fld} mismatch on rid={lr['rid']}")
            for fld in ("opt_obj", "f_ge_min2_lp_lb", "f_ge_min2_safe_lb", "margin_m"):
                v = ar.get(fld)
                if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)):
                    raise RuntimeError(f"Read-only check: fmin2_pruning_check.json {fld} non-finite on rid={lr['rid']}")
                if abs(v - lr[fld]) > 1e-4:
                    raise RuntimeError(f"Read-only check: fmin2_pruning_check.json {fld} mismatch on rid={lr['rid']} ({v} vs {lr[fld]})")
    print(f"SUMMARY: {len(pruned)}/{len(closed_rad)} pruned at root for F>=F_min+2; not_pruned_by_base_lp ({len(unpruned)}): {unpruned}")


if __name__ == "__main__":
    main()
