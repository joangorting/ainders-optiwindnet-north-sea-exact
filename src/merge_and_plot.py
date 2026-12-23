"""Authoritative merger for Phase A + Phase B results: re-verifies all closed primals, computes cumulative runtimes & full DB audit, and writes merged_summary.json."""
import json
import math
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db
from verifier import verify_primal
from verify_certificate import _loads_json_strict

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"


def _sanitize_json(o):
    if isinstance(o, float):
        return None if (math.isinf(o) or math.isnan(o)) else o
    if isinstance(o, dict):
        return {k: _sanitize_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_sanitize_json(v) for v in o]
    return o


VALID_SEPARATOR_VERSIONS = ("archived_pre_fix", "post_fix_v2")


def _norm_sep_version(rec):
    v = rec.get("separator_version")
    v = "archived_pre_fix" if v is None else str(v)
    if v not in VALID_SEPARATOR_VERSIONS:
        raise RuntimeError(f"Unrecognized separator_version {v!r} on rid={rec.get('rid')} (allowed: {VALID_SEPARATOR_VERSIONS})")
    return v


EXPECTED_PHASE_A_RIDS = [
    58, 59, 60, 65, 69, 95, 105, 128, 3057, 3062, 3067, 22163, 22166, 22168, 22170,
    22174, 22175, 22194, 32580, 33131, 33251, 33736, 34351, 34505, 34990, 35056,
    35182, 35263, 35348, 35900, 36049, 36527, 36708, 36971, 36981, 40439, 40467,
    40535, 40664, 42121, 42335, 44403, 44414, 44466, 44774, 45261, 45461, 45758,
    45764, 45774, 45785, 45786, 45793, 45799, 45814, 45816, 45840, 45848, 45856,
    45865, 45866, 45871, 45876,
]
EXPECTED_PHASE_B_RIDS = [33027, 33624, 35900, 36658, 42335, 45711, 45758, 45793, 45816, 45848]
EXPECTED_PHASE_OVERLAP = [35900, 42335, 45758, 45793, 45816, 45848]


def load_merged_by_rid_with_provenance():
    if not (os.path.exists("phaseA_results.jsonl") and os.path.exists("phaseB_results.jsonl")):
        raise RuntimeError("Refusing to merge: both phaseA_results.jsonl and phaseB_results.jsonl are required.")
    pa = {}
    raw_versions = set()
    for _ln, line in enumerate(open("phaseA_results.jsonl"), 1):
        r = _loads_json_strict(line, label=f"phaseA_results.jsonl:{_ln}")
        rid = r["rid"]
        if rid in pa:
            raise RuntimeError(f"Duplicate rid={rid} in phaseA_results.jsonl")
        raw_versions.add(_norm_sep_version(r))
        pa[rid] = r
    pb = {}
    for _ln, line in enumerate(open("phaseB_results.jsonl"), 1):
        r = _loads_json_strict(line, label=f"phaseB_results.jsonl:{_ln}")
        rid = r["rid"]
        if rid in pb:
            raise RuntimeError(f"Duplicate rid={rid} in phaseB_results.jsonl")
        raw_versions.add(_norm_sep_version(r))
        pb[rid] = r
    if len(pa) != 63 or len(pb) != 10:
        raise RuntimeError(f"Incomplete raw phase logs: expected 63 Phase A and 10 Phase B unique records, got {len(pa)} and {len(pb)}")
    if sorted(pa) != EXPECTED_PHASE_A_RIDS:
        raise RuntimeError("Phase A RID set mismatch vs canonical 63-instance suite")
    if sorted(pb) != EXPECTED_PHASE_B_RIDS:
        raise RuntimeError("Phase B RID set mismatch vs canonical 10-instance suite")
    overlap = sorted(set(pa) & set(pb))
    if overlap != EXPECTED_PHASE_OVERLAP:
        raise RuntimeError(f"Phase A/B overlap mismatch: got {overlap}, expected {EXPECTED_PHASE_OVERLAP}")
    if len(set(pa) | set(pb)) != 67:
        raise RuntimeError(f"Expected 67 distinct union RIDs across Phase A+B, got {len(set(pa) | set(pb))}")
    if len(raw_versions) != 1:
        raise RuntimeError(
            f"Refusing to merge mixed or missing Phase A/B separator versions: {sorted(raw_versions)}. "
            "Regenerate both Phase A and Phase B under a single recognized separator version."
        )
    single_ver = next(iter(raw_versions))

    merged_by_rid = {}
    for rid in sorted(set(pa) | set(pb)):
        ra = pa.get(rid)
        rb = pb.get(rid)
        if ra is not None and rb is not None:
            if rb["closed"] and not ra["closed"]:
                best = dict(rb)
            elif ra["closed"] and not rb["closed"]:
                best = dict(ra)
            elif rb["our_gap_pct"] is not None and (ra["our_gap_pct"] is None or rb["our_gap_pct"] < ra["our_gap_pct"] - 1e-6):
                best = dict(rb)
            elif rb["our_bnd"] > ra["our_bnd"] + 1e-6:
                best = dict(rb)
            else:
                best = dict(ra)
            # Preserve best primal (our_obj + best_arcs) and best dual bound across both phases!
            primal_cands = [x for x in (ra, rb) if x.get("our_obj") is not None]
            if primal_cands:
                best_p = min(primal_cands, key=lambda x: x["our_obj"])
                best["our_obj"] = best_p["our_obj"]
                if best_p.get("best_arcs") is not None:
                    best["best_arcs"] = best_p["best_arcs"]
            best["our_bnd"] = max(ra["our_bnd"], rb["our_bnd"])
            if best.get("our_obj") is not None and best["our_obj"] > 0:
                best["our_gap_pct"] = max(0.0, (best["our_obj"] - best["our_bnd"]) / best["our_obj"] * 100.0)
            best["phaseA_runtime"] = float(ra["total_runtime"])
            best["phaseB_runtime"] = float(rb["total_runtime"])
            best["cumulative_runtime"] = float(ra["total_runtime"]) + float(rb["total_runtime"])
            best["rerun_in_phaseB"] = True
        elif rb is not None:
            best = dict(rb)
            best["phaseA_runtime"] = 0.0
            best["phaseB_runtime"] = float(rb["total_runtime"])
            best["cumulative_runtime"] = float(rb["total_runtime"])
            best["rerun_in_phaseB"] = False
        else:
            best = dict(ra)
            best["phaseA_runtime"] = float(ra["total_runtime"])
            best["phaseB_runtime"] = 0.0
            best["cumulative_runtime"] = float(ra["total_runtime"])
            best["rerun_in_phaseB"] = False
        best["phase_versions"] = sorted({v for v in (
            _norm_sep_version(ra) if ra is not None else None,
            _norm_sep_version(rb) if rb is not None else None,
        ) if v is not None})
        if single_ver != "archived_pre_fix":
            best["separator_version"] = single_ver
        merged_by_rid[rid] = best
    return merged_by_rid, single_ver


def load_merged_by_rid():
    merged_by_rid, _ = load_merged_by_rid_with_provenance()
    return merged_by_rid


def build_merged_summary(write_file=True):
    merged_by_rid, provenance_version = load_merged_by_rid_with_provenance()

    merged = sorted(
        merged_by_rid.values(),
        key=lambda x: (0 if x["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt") else 1, x["T"], x["name"], x["topology"], x["cap"]),
    )

    n_total = len(merged)
    n_closed = 0
    n_beat_primal = 0
    n_equal_primal = 0
    n_worse_primal = 0
    n_beat_dual = 0
    danish_total = 0
    danish_closed = 0
    closed_list = []

    for r in merged:
        inst = export_instance_from_db(DB, r["rid"])
        for _fk in ("name", "T", "R", "topology", "cap"):
            if r.get(_fk) != inst[_fk]:
                raise RuntimeError(f"Raw record metadata mismatch on rid={r['rid']} key={_fk!r}: {r.get(_fk)!r} vs DB {inst[_fk]!r}")
        if r.get("instance_sha256") is not None and r["instance_sha256"] != inst["sha256"]:
            raise RuntimeError(f"Raw record instance_sha256 mismatch on rid={r['rid']}: {r['instance_sha256']} vs DB {inst['sha256']}")
        r["instance_sha256"] = inst["sha256"]
        if r["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt"):
            danish_total += 1
            if r["closed"]:
                danish_closed += 1
        if r["closed"]:
            n_closed += 1
            closed_list.append(r)
            ok, rep = verify_primal(inst, r["best_arcs"], check_exact_geometry=True)
            if not ok:
                raise RuntimeError(f"Re-verification failed on {r['rid']} {r['name']}: {rep}")
            if abs(rep["cost_float"] - r["our_obj"]) >= 1e-6 or rep["geom_crossings"] != 0:
                raise RuntimeError(f"Exact cost/crossing check failed on {r['rid']}: {rep}")
        our_obj = r["our_obj"]
        pub_obj = r["pub_best_obj"]
        if our_obj is not None and our_obj < pub_obj - 1e-4:
            n_beat_primal += 1
        elif our_obj is not None and abs(our_obj - pub_obj) <= 1e-4:
            n_equal_primal += 1
        else:
            n_worse_primal += 1
        if r["our_bnd"] > r["pub_best_bnd"] + 1e-4:
            n_beat_dual += 1

    closed_with_cuts = sum(
        1 for r in closed_list if any((b["n_rci"] + b["n_ext"]) > 0 for b in r["branches"])
    )
    solvers_set = sorted({r["pub_solvers"] for r in merged})
    cum_ratios = [r["pub_max_rt"] / r["cumulative_runtime"] for r in closed_list]

    con = sqlite3.connect(DB)
    cur = con.cursor()
    rows255 = cur.execute("""
    SELECT MIN(r.id), n.name, c.topology, c.capacity, MIN(r.objective), MAX(r.bound)
    FROM routeset r
    JOIN nodeset n ON r.nodes_id=n.digest
    JOIN constraintset c ON r.constraints_id=c.digest
    WHERE n.name NOT LIKE '!%' AND r.bound IS NOT NULL
      AND c.substation_feeders IS NULL AND c.max_substation_feeders IS NULL AND c.max_substation_loads IS NULL
      AND c.max_link_length IS NULL AND c.balanced = 0
    GROUP BY r.nodes_id, r.constraints_id
    HAVING (MIN(r.objective) - MAX(r.bound)) / MIN(r.objective) > 0.005
    """).fetchall()
    n_hyp = sum(1 for x in rows255 if x[1].startswith("Cazzaro-") or x[1].startswith("Yi-"))
    n_mod = sum(1 for x in rows255 if not (x[1].startswith("Cazzaro-") or x[1].startswith("Yi-")) and (".1_OSS" in x[1] or ".solid" in x[1]))
    n_unmod = len(rows255) - n_hyp - n_mod

    cross_topo = {}
    for r in closed_list:
        nid, cap = cur.execute("""
            SELECT r.nodes_id, c.capacity FROM routeset r JOIN constraintset c ON r.constraints_id=c.digest WHERE r.id=?
        """, (r["rid"],)).fetchone()
        br_bnd = cur.execute("""
            SELECT MAX(r.bound) FROM routeset r JOIN constraintset c ON r.constraints_id=c.digest
            WHERE r.nodes_id=? AND c.capacity=? AND c.topology='branched' AND r.bound IS NOT NULL
        """, (nid, cap)).fetchone()[0]
        if br_bnd is not None and r["topology"] == "radial":
            best_cross_bnd = max(r["pub_best_bnd"], float(br_bnd))
            cross_gap = (r["pub_best_obj"] - best_cross_bnd) / r["pub_best_obj"] * 100.0
            cross_topo[str(r["rid"])] = dict(br_bnd=float(br_bnd), cross_gap_pct=cross_gap)

    gurobi_rts = cur.execute("""
    SELECT DISTINCT json_extract(m.options, '$.time_limit')
    FROM routeset r JOIN nodeset n ON r.nodes_id=n.digest JOIN method m ON r.method_id=m.digest
    WHERE n.name NOT LIKE '!%' AND m.creator='MILP.pyomo.gurobi'
    """).fetchall()

    threads_recorded = 0
    threads_vals = set()
    warmstarts = {}
    for r in merged:
        misc = json.loads(cur.execute("SELECT misc FROM routeset WHERE id=?", (r["rid"],)).fetchone()[0])
        th = misc.get("solver_details", {}).get("threads")
        if th is not None:
            threads_recorded += 1
            threads_vals.add(th)
        ws = misc.get("warmstart")
        if ws:
            warmstarts[ws] = warmstarts.get(ws, 0) + 1
    con.close()

    n_suite_mod = sum(1 for r in merged if ".1_OSS" in r["name"] or ".solid" in r["name"])
    n_30_mod = sum(1 for r in closed_list if ".1_OSS" in r["name"] or ".solid" in r["name"])
    n_30_cross_gt05 = sum(
        1 for r in closed_list if cross_topo.get(str(r["rid"]), {}).get("cross_gap_pct", r["pub_gap_pct"]) > 0.5
    )
    n_dk_cross_gt05 = sum(
        1 for r in closed_list
        if r["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt")
        and cross_topo.get(str(r["rid"]), {}).get("cross_gap_pct", r["pub_gap_pct"]) > 0.5
    )

    summary = {
        "provenance_version": provenance_version,
        "n_total": n_total,
        "n_farms": len({r["name"] for r in merged}),
        "n_closed": n_closed,
        "n_closed_farms": len({r["name"] for r in closed_list}),
        "danish_total": danish_total,
        "danish_closed": danish_closed,
        "n_beat_primal": n_beat_primal,
        "n_equal_primal": n_equal_primal,
        "n_worse_primal": n_worse_primal,
        "n_beat_dual": n_beat_dual,
        "closed_with_cuts": closed_with_cuts,
        "pub_solvers": solvers_set,
        "min_cum_ratio_closed": float(np.min(cum_ratios)),
        "median_cum_ratio_closed": float(np.median(cum_ratios)),
        "geomean_cum_ratio_closed": float(np.exp(np.mean(np.log(cum_ratios)))),
        "max_cum_ratio_closed": float(np.max(cum_ratios)),
        "db_audit": {
            "total_255": len(rows255),
            "hypothetical_255": n_hyp,
            "modified_variants_255": n_mod,
            "unmodified_real_255": n_unmod,
            "suite_total": n_total,
            "suite_modified": n_suite_mod,
            "closed30_modified": n_30_mod,
            "closed30_strict_gt05_cross_topo": n_30_cross_gt05,
            "danish_strict_gt05_cross_topo": n_dk_cross_gt05,
            "gurobi_nonaug_timelimits_s": sorted([x[0] for x in gurobi_rts if x[0] is not None]),
            "cplex_threads_recorded": threads_recorded,
            "cplex_threads_values": sorted(threads_vals),
            "cplex_warmstarts": dict(sorted(warmstarts.items())),
            "cross_topo_sub05": {rid: v for rid, v in cross_topo.items() if v["cross_gap_pct"] <= 0.5},
        },
        "records": [_sanitize_json({k: v for k, v in r.items() if k != "best_arcs"}) for r in merged],
    }
    sanitized = _sanitize_json(summary)
    if write_file:
        os.makedirs("paper", exist_ok=True)
        payload = json.dumps(sanitized, indent=2, allow_nan=False)
        with open("merged_summary.json", "w") as f:
            f.write(payload)
        print(f"MERGED SUMMARY: {n_closed}/{n_total} CLOSED 0.00% across {summary['n_closed_farms']} farms (Danish: {danish_closed}/{danish_total})")
        print(f"Primal better/equal/worse: {n_beat_primal}/{n_equal_primal}/{n_worse_primal} | Beat Dual: {n_beat_dual}/{n_total}")
        print(f"Cumulative ratios: min={summary['min_cum_ratio_closed']:.1f}x, median={summary['median_cum_ratio_closed']:.1f}x, geomean={summary['geomean_cum_ratio_closed']:.1f}x, max={summary['max_cum_ratio_closed']:.1f}x")
    return sanitized


if __name__ == "__main__":
    build_merged_summary()
