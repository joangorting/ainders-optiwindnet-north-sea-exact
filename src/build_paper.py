"""Generate RC1 publication-grade LaTeX manuscript & all 3 unobstructed vector PDF figures directly from verified JSONs."""
import hashlib
import io
import json
import math
import sqlite3
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db
from verifier import verify_primal
from verify_certificate import verify_certificate_file, _load_json_strict
from merge_and_plot import load_merged_by_rid_with_provenance, build_merged_summary

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
ALLOW_FRESH = "--allow-fresh" in sys.argv[1:]


def _req_num(v, label):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise RuntimeError(f"Refusing to build manuscript: {label} must be a finite JSON number, got {type(v).__name__}: {v!r}")
    return float(v)


def _verify_frozen_manifest(manifest_path="MANIFEST.sha256"):
    with open(manifest_path) as mf:
        lines = [ln.strip() for ln in mf if ln.strip()]
    if len(lines) != 16:
        raise RuntimeError(f"Expected 16 entries in {manifest_path}, got {len(lines)}")
    for ln in lines:
        parts = ln.split()
        if len(parts) != 2:
            raise RuntimeError(f"Malformed manifest line: {ln!r}")
        expected_hex, rel_path = parts
        h = hashlib.sha256()
        with open(rel_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        actual_hex = h.hexdigest()
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"Frozen artifact SHA-256 mismatch on {rel_path}: got {actual_hex}, expected {expected_hex} "
                "(pass --allow-fresh only when intentionally building from freshly regenerated logs)"
            )


if not ALLOW_FRESH:
    _verify_frozen_manifest()
summary = _load_json_strict("merged_summary.json")
ablation = _load_json_strict("ablation_results.json")
ctrl_scf_list = _load_json_strict("controlled_scf_baseline.json")
ctrl_scf = {c["rid"]: c for c in ctrl_scf_list}
certs = _load_json_strict("certs_summary.json")
_detour_list = _load_json_strict("detour_and_db_check.json")
detours = {d["rid"]: d for d in _detour_list}
scf_match = _load_json_strict("scf_match_log.json")
fmin2_data = _load_json_strict("fmin2_pruning_check.json")
min_cert_gap = min(c["abs_gap_m"] for c in certs)
max_cert_gap = max(c["abs_gap_m"] for c in certs)
min_cert_leaves = min(c["dual_leaves"] for c in certs)
max_cert_leaves = max(c["dual_leaves"] for c in certs)
n_certs_with_cuts = sum(1 for c in certs if (c["n_rci"] + c["n_ext"]) > 0)
tot_cert_rci = sum(c["n_rci"] for c in certs)
tot_cert_ext = sum(c["n_ext"] for c in certs)
dba = summary["db_audit"]

recs = summary["records"]

# Fail-closed soundness, full merged reconciliation, live certificate & detour DB binding, and auxiliary consistency gate
VALID_PROV_VERSIONS = ("archived_pre_fix", "post_fix_v2")
EXPECTED_CERT_RIDS = [105, 128, 34351, 44414, 44774, 45865, 45876]
EXPECTED_ABL_RIDS = [105, 128, 22174, 35263, 36981, 44414, 45786, 45840, 45865, 45876]
EXPECTED_CLOSED_RIDS = [
    105, 128, 32580, 33131, 33251, 33624, 34351, 34505, 35056, 35182,
    35263, 35348, 35900, 36527, 36658, 36981, 42121, 44403, 44414, 44774,
    45461, 45758, 45785, 45786, 45793, 45814, 45840, 45865, 45866, 45876,
]
EXPECTED_DUAL_WIN_RIDS = [
    105, 128, 3057, 22163, 22168, 22170, 22174, 22175, 32580, 33027, 33131, 33251,
    33624, 33736, 34351, 34505, 34990, 35056, 35182, 35263, 35348, 35900, 36049,
    36527, 36658, 36708, 36971, 36981, 40439, 40467, 42121, 42335, 44403, 44414,
    44466, 44774, 45461, 45711, 45758, 45785, 45786, 45793, 45799, 45814, 45816,
    45840, 45848, 45856, 45865, 45866, 45871, 45876,
]

# 1. Exact full-tree reconciliation of merged_summary.json against raw Phase A (63) + Phase B (10) + live SQLite DB
_raw_merged, _raw_prov_ver = load_merged_by_rid_with_provenance()
_expected_summary = build_merged_summary(write_file=False)
if summary != _expected_summary:
    # Provide an informative diagnostic on first mismatch
    for _sk in sorted(set(summary) | set(_expected_summary)):
        if _sk == "records":
            continue
        if summary.get(_sk) != _expected_summary.get(_sk):
            raise RuntimeError(f"Refusing to build manuscript: merged_summary.json top-level {_sk!r} disagrees with live recomputation from Phase A+B logs (re-run src/merge_and_plot.py)")
    _exp_by_rid = {r["rid"]: r for r in _expected_summary["records"]}
    for _r in recs:
        _er = _exp_by_rid.get(_r.get("rid"))
        if _r != _er:
            raise RuntimeError(f"Refusing to build manuscript: merged_summary.json record rid={_r.get('rid')} disagrees with live recomputation from Phase A+B logs (re-run src/merge_and_plot.py)")
    raise RuntimeError("Refusing to build manuscript: merged_summary.json disagrees with live recomputation from Phase A+B logs")
by_rid = {r["rid"]: r for r in recs}
is_fresh_mip_run = (_raw_prov_ver != "archived_pre_fix")
_fresh_mip_versions = [_raw_prov_ver] if is_fresh_mip_run else []
_fresh_mip_versions_tex = _raw_prov_ver.replace("_", r"\_") if is_fresh_mip_run else ""

# 2. Live re-verification & COMPLETE key/identity/baseline binding of all 7 Tier-1 proof certificates
_cert_rids = [c.get("rid") for c in certs]
if len(certs) != len(EXPECTED_CERT_RIDS) or sorted(_cert_rids) != EXPECTED_CERT_RIDS or len(set(_cert_rids)) != len(EXPECTED_CERT_RIDS):
    raise RuntimeError(f"Refusing to build manuscript: certs_summary.json must contain exact unique 7 Tier-1 certs {EXPECTED_CERT_RIDS}, got {_cert_rids}")
for _c in certs:
    _rid = _c["rid"]
    _mr = by_rid[_rid]
    _live = verify_certificate_file(f"certs/cert_{_rid}.json")
    if _live["rid"] != _rid or _live["name"] != _mr["name"] or _live["topology"] != _mr["topology"] or _live["cap"] != _mr["cap"]:
        raise RuntimeError(f"Refusing to build manuscript: live certs/cert_{_rid}.json identity mismatch vs merged rid={_rid}")
    if _live["instance_sha256"] != _mr["instance_sha256"]:
        raise RuntimeError(f"Refusing to build manuscript: live certs/cert_{_rid}.json instance_sha256 mismatch vs merged_summary.json")
    if abs(_live["ub_exact"] - _mr["our_obj"]) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: live certs/cert_{_rid}.json UB {_live['ub_exact']} != merged our_obj {_mr['our_obj']}")
    if abs(_req_num(_c.get("pub_best_obj"), f"certs[{_rid}].pub_best_obj") - _req_num(_mr["pub_best_obj"], f"merged[{_rid}].pub_best_obj")) > 1e-4 or abs(_req_num(_c.get("pub_gap_pct"), f"certs[{_rid}].pub_gap_pct") - _req_num(_mr["pub_gap_pct"], f"merged[{_rid}].pub_gap_pct")) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: certs_summary.json published baseline mismatch vs merged_summary.json on rid={_rid}")
    for _k, _lv in _live.items():
        if _c.get(_k) != _lv:
            raise RuntimeError(f"Refusing to build manuscript: certs_summary.json mismatch vs live certs/cert_{_rid}.json on key {_k!r} ({_c.get(_k)!r} vs {_lv!r})")
    if not (0.0 <= _live["abs_gap_m"] <= 1e-4):
        raise RuntimeError(f"Refusing to build manuscript: live certificate rid={_rid} gap out of bounds: {_live['abs_gap_m']}")

# 3. Complete PathFinder detour_and_db_check.json binding (coverage, objective/arithmetic, live SQLite DB min lengths, 0 errors)
_detour_rids = [d.get("rid") for d in _detour_list]
if len(_detour_rids) != len(set(_detour_rids)):
    raise RuntimeError("Refusing to build manuscript: duplicate rid entries in detour_and_db_check.json")
_expected_detour_rids = sorted(
    r["rid"] for r in recs
    if r["closed"] or (r["our_obj"] is not None and r["our_obj"] < r["pub_best_obj"] - 1e-4)
)
if sorted(_detour_rids) != _expected_detour_rids:
    raise RuntimeError(
        f"Refusing to build manuscript: detour_and_db_check.json RID coverage mismatch "
        f"(got {len(_detour_rids)} RIDs, expected {len(_expected_detour_rids)} covering all closed/improved instances)"
    )
_con_chk = sqlite3.connect(DB)
for _rid, _d in detours.items():
    _mr = by_rid[_rid]
    if "val_errors" not in _d or _d["val_errors"] != 0:
        raise RuntimeError(f"Refusing to build manuscript: missing or non-zero PathFinder validate_routeset errors on rid={_rid}")
    if _d.get("closed") != _mr["closed"] or _d.get("name") != _mr["name"] or _d.get("topology") != _mr["topology"] or _d.get("cap") != _mr["cap"]:
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json metadata mismatch on rid={_rid}")
    if abs(_req_num(_d["our_obj"], f"detour[{_rid}].our_obj") - _req_num(_mr["our_obj"], f"merged[{_rid}].our_obj")) > 1e-4 or abs(_req_num(_d["pub_exact_obj"], f"detour[{_rid}].pub_exact_obj") - _req_num(_mr["pub_best_obj"], f"merged[{_rid}].pub_best_obj")) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json objective mismatch vs merged_summary.json on rid={_rid}")
    if abs(_req_num(_d["d_obj"], f"detour[{_rid}].d_obj") - (_req_num(_d["pub_exact_obj"], f"detour[{_rid}].pub_exact_obj") - _req_num(_d["our_obj"], f"detour[{_rid}].our_obj"))) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json inconsistent d_obj on rid={_rid}")
    if abs(_req_num(_d["d_post_len"], f"detour[{_rid}].d_post_len") - (_req_num(_d["pub_exact_len"], f"detour[{_rid}].pub_exact_len") - _req_num(_d["our_post_len"], f"detour[{_rid}].our_post_len"))) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json inconsistent d_post_len arithmetic on rid={_rid}")
    _db_same_len, _db_same_obj = _con_chk.execute("""
        SELECT MIN(r.length), MIN(r.objective)
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        WHERE n.name=? AND c.topology=? AND c.capacity=? AND c.feeder_route='segmented' AND c.balanced=0
    """, (_mr["name"], _mr["topology"], _mr["cap"])).fetchone()
    _db_any_len, _db_any_obj = _con_chk.execute("""
        SELECT MIN(r.length), MIN(r.objective)
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        WHERE n.name=? AND c.capacity=? AND c.feeder_route='segmented' AND c.balanced=0
    """, (_mr["name"], _mr["cap"])).fetchone()
    if (abs(_req_num(_d["db_same_topo_min_len"], f"detour[{_rid}].db_same_topo_min_len") - float(_db_same_len)) > 1e-4
            or abs(_req_num(_d["db_any_topo_min_len"], f"detour[{_rid}].db_any_topo_min_len") - float(_db_any_len)) > 1e-4
            or abs(_req_num(_d["db_same_topo_min_obj"], f"detour[{_rid}].db_same_topo_min_obj") - float(_db_same_obj)) > 1e-4
            or abs(_req_num(_d["db_any_topo_min_obj"], f"detour[{_rid}].db_any_topo_min_obj") - float(_db_any_obj)) > 1e-4):
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json DB min mismatch vs SQLite on rid={_rid}")
    _db_row_len = _con_chk.execute("SELECT length FROM routeset WHERE id=?", (_rid,)).fetchone()[0]
    if abs(_req_num(_d["pub_exact_len"], f"detour[{_rid}].pub_exact_len") - float(_db_row_len)) > 1e-4 or _d.get("T") != _mr["T"]:
        raise RuntimeError(f"Refusing to build manuscript: detour_and_db_check.json pub_exact_len/T mismatch vs SQLite on rid={_rid}")
_con_chk.close()

# 4. Complete auxiliary evidence reconciliation (scf_match_log, fmin2_pruning_check, ablation_results, controlled_scf_baseline)
_scf_recs = scf_match.get("records")
if not isinstance(_scf_recs, list) or len(_scf_recs) != 10 or sorted(r.get("rid") for r in _scf_recs) != EXPECTED_ABL_RIDS:
    raise RuntimeError("Refusing to build manuscript: scf_match_log.json must contain all 10 flagship ablation RIDs")
for _sr in _scf_recs:
    _smr = by_rid[_sr["rid"]]
    if (_sr.get("name") != _smr["name"] or _sr.get("topo") != _smr["topology"] or _sr.get("cap") != _smr["cap"]
            or _sr["abs_diff_m"] < 0 or _sr["abs_diff_m"] >= 1e-7
            or abs(_sr["abs_diff_m"] - abs(_sr["standalone_scf_lp"] - _sr["native_optiwindnet_lp"])) > 1e-10):
        raise RuntimeError(f"Refusing to build manuscript: scf_match_log.json invalid record on rid={_sr.get('rid')}")
if not (0.0 <= scf_match["max_abs_diff_m"] < 1e-7) or abs(scf_match["max_abs_diff_m"] - max(r["abs_diff_m"] for r in _scf_recs)) > 1e-12:
    raise RuntimeError(f"Refusing to build manuscript: scf_match_log.json inconsistent max_abs_diff_m ({scf_match.get('max_abs_diff_m')})")
_scf_by_rid = {r["rid"]: r for r in _scf_recs}

if len(ablation) != 10 or sorted(a["rid"] for a in ablation) != EXPECTED_ABL_RIDS:
    raise RuntimeError("Refusing to build manuscript: ablation_results.json must contain exact 10 flagship RIDs")
if len(ctrl_scf_list) != 10 or sorted(ctrl_scf) != EXPECTED_ABL_RIDS:
    raise RuntimeError("Refusing to build manuscript: controlled_scf_baseline.json must contain exact 10 flagship RIDs")
for _a in ablation:
    _rid = _a["rid"]
    _mr = by_rid[_rid]
    _cs = ctrl_scf[_rid]
    if _a["name"] != _mr["name"] or _a["T"] != _mr["T"] or _a["topo"] != _mr["topology"] or _a["cap"] != _mr["cap"]:
        raise RuntimeError(f"Refusing to build manuscript: ablation_results.json metadata mismatch on rid={_rid}")
    if abs(_a["cplex_bnd"] - _mr["cplex_bnd"]) > 1e-4 or abs(_a["L0_SCF"] - _scf_by_rid[_rid]["standalone_scf_lp"]) > 1e-5:
        raise RuntimeError(f"Refusing to build manuscript: ablation_results.json L0/CPLEX mismatch on rid={_rid}")
    _layers = [_a["L0_SCF"], _a["L1_LI"], _a["L2_Fdisj"], _a["L3_Cliq"], _a["L4_2cyc_SA"], _a["L5_RCI_Ext"]]
    if any(_layers[i] > _layers[i + 1] + 1e-4 for i in range(len(_layers) - 1)):
        raise RuntimeError(f"Refusing to build manuscript: non-monotonic ablation LP layers on rid={_rid}: {_layers}")
    if _a["L5_RCI_Ext"] <= _mr["cplex_bnd"] + 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: ablation L5 no longer beats CPLEX on rid={_rid}")
    if (_cs["name"] != _mr["name"] or _cs["T"] != _mr["T"] or _cs["topo"] != _mr["topology"] or _cs["cap"] != _mr["cap"]
            or _cs["ours_closed"] != _mr["closed"] or abs(_cs["ours_bnd"] - _mr["our_bnd"]) > 1e-4
            or abs(_cs["cplex_bnd"] - _mr["cplex_bnd"]) > 1e-4 or abs(_cs["cplex_obj"] - _mr["cplex_obj"]) > 1e-4
            or abs(_a["cplex_obj"] - _mr["cplex_obj"]) > 1e-4
            or abs(_cs["ours_rt"] - _mr["cumulative_runtime"]) > 1e-4):
        raise RuntimeError(f"Refusing to build manuscript: controlled_scf_baseline.json / ablation mismatch vs merged on rid={_rid}")
    if _mr["our_obj"] is not None and abs(_cs["ours_obj"] - _mr["our_obj"]) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: controlled_scf_baseline.json ours_obj mismatch on rid={_rid}")
    _exp_own_gap = 100.0 * (_cs["scf_highs_obj"] - _cs["scf_highs_bnd"]) / _cs["scf_highs_obj"]
    if abs(_cs["scf_highs_gap_pct"] - _exp_own_gap) > 1e-4 or _cs["scf_highs_bnd"] < _a["L0_SCF"] - 1e-3:
        raise RuntimeError(f"Refusing to build manuscript: controlled_scf_baseline.json inconsistent SCF gap/bound on rid={_rid}")

closed_recs = [r for r in recs if r["closed"]]
_closed_rad_rids = sorted(r["rid"] for r in closed_recs if r["topology"] == "radial")
_fm_recs = fmin2_data.get("records")
if not isinstance(_fm_recs, list) or sorted(x.get("rid") for x in _fm_recs) != _closed_rad_rids:
    raise RuntimeError("Refusing to build manuscript: fmin2_pruning_check.json records must cover all 28 closed radial RIDs")
_fm_pruned = [x["rid"] for x in _fm_recs if x["pruned_at_root"]]
_fm_unpruned = [x["rid"] for x in _fm_recs if not x["pruned_at_root"]]
if (fmin2_data.get("n_closed_radial") != len(_fm_recs)
        or fmin2_data.get("n_pruned_f_ge_min2") != len(_fm_pruned)
        or fmin2_data.get("n_not_pruned_by_base_lp") != len(_fm_unpruned)
        or fmin2_data.get("pruned_rids") != _fm_pruned
        or fmin2_data.get("not_pruned_by_base_lp_rids") != _fm_unpruned):
    raise RuntimeError("Refusing to build manuscript: fmin2_pruning_check.json aggregates disagree with its records")
for _fr in _fm_recs:
    _rid = _fr["rid"]
    if abs(_fr["opt_obj"] - by_rid[_rid]["our_obj"]) > 1e-4 or abs(_fr["margin_m"] - (_fr["f_ge_min2_safe_lb"] - _fr["opt_obj"])) > 1e-4:
        raise RuntimeError(f"Refusing to build manuscript: fmin2_pruning_check.json arithmetic mismatch on rid={_rid}")
    if _fr["pruned_at_root"] != (_fr["f_ge_min2_safe_lb"] >= _fr["opt_obj"] - 1e-4):
        raise RuntimeError(f"Refusing to build manuscript: fmin2_pruning_check.json pruned_at_root mismatch on rid={_rid}")

# 5. Exact outcome-set & summary-count parity with manuscript case-study commentary
n_closed_rad = sum(1 for r in closed_recs if r["topology"] == "radial")
n_closed_br = sum(1 for r in closed_recs if r["topology"] == "branched")
n_closed_1oss = sum(1 for r in closed_recs if ".1_OSS" in r["name"])
n_closed_unmod = len(closed_recs) - n_closed_1oss
n_tier2 = len(closed_recs) - len(certs)
n_ctrl_closed = sum(1 for a in ablation if by_rid[a["rid"]]["closed"])
n_scf_closed = sum(1 for c in ctrl_scf.values() if c["scf_highs_status"] == "Optimal")
n_abl_l5_lift = sum(1 for a in ablation if a["L5_RCI_Ext"] - a["L4_2cyc_SA"] > 1e-4)
n_longer_det = sum(1 for d in detours.values() if d["closed"] and d["d_post_len"] < -0.01)
tot_farkas_leaves = sum(c["farkas_leaves"] for c in certs)
n_rad_certs = sum(1 for c in certs if c["topology"] == "radial")
n_br_certs = sum(1 for c in certs if c["topology"] == "branched")
n_fmin2_rad = fmin2_data["n_closed_radial"]
n_fmin2_pruned = fmin2_data["n_pruned_f_ge_min2"]
n_fmin2_unpruned = fmin2_data["n_not_pruned_by_base_lp"]
fmin2_unpruned_ids_tex = ", ".join(str(x) for x in fmin2_data["not_pruned_by_base_lp_rids"])
n_cross_all = dba["closed30_strict_gt05_cross_topo"]
n_cross_dk = dba["danish_strict_gt05_cross_topo"]

if sorted(r["rid"] for r in closed_recs) != EXPECTED_CLOSED_RIDS or summary["n_closed"] != 30 or summary["danish_closed"] != 10:
    raise RuntimeError(
        "Refusing to build manuscript: closed instance ID set diverged from hand-written case commentary; "
        "update Section 3 discussion prose before rebuilding."
    )
if n_ctrl_closed != 9 or n_scf_closed != 0 or n_abl_l5_lift != 7 or n_longer_det != 4:
    raise RuntimeError(
        f"Refusing to build manuscript: benchmark summary counts diverged from prose "
        f"(ctrl_closed={n_ctrl_closed}, scf_closed={n_scf_closed}, abl_l5_lift={n_abl_l5_lift}, longer_det={n_longer_det})"
    )
if n_cross_all != 27 or n_cross_dk != 8:
    raise RuntimeError(f"Refusing to build manuscript: cross-topology counts diverged ({n_cross_all}, {n_cross_dk})")
if n_fmin2_pruned != 20 or n_fmin2_rad != 28 or n_fmin2_unpruned != 8:
    raise RuntimeError(f"Refusing to build manuscript: fmin2 counts diverged ({n_fmin2_pruned}/{n_fmin2_rad}, {n_fmin2_unpruned})")
_dual_win_rids = sorted(r["rid"] for r in recs if r["our_bnd"] > r["pub_best_bnd"] + 1e-4)
if _dual_win_rids != EXPECTED_DUAL_WIN_RIDS:
    raise RuntimeError(
        f"Refusing to build manuscript: dual-win RID set diverged from Section 3.4 prose "
        f"(got {len(_dual_win_rids)} RIDs vs expected 52 exact RIDs)"
    )
if by_rid[22166]["our_bnd"] <= by_rid[22166]["cplex_bnd"] or by_rid[22166]["our_bnd"] >= by_rid[22166]["pub_best_bnd"]:
    raise RuntimeError("Refusing to build manuscript: ID 22166 no longer sits between CPLEX and Gurobi bounds as described in Section 3.4")
_sev_br_rids = sorted(r["rid"] for r in recs if (not r["closed"]) and r["topology"] == "branched" and (r["our_gap_pct"] is not None) and r["our_gap_pct"] >= 50.0)
if _sev_br_rids != [58, 59, 60, 95, 3067]:
    raise RuntimeError(
        f"Refusing to build manuscript: severe-failure branched set (>=50% gap) diverged from prose (got {_sev_br_rids}, expected [58, 59, 60, 95, 3067]); "
        "update Section 3.4 failure commentary before rebuilding."
    )
_bors_gaps = [by_rid[x]["our_gap_pct"] for x in (58, 59, 60)]
if (abs(by_rid[3067]["our_gap_pct"] - 80.1) > 0.1 or abs(by_rid[95]["our_gap_pct"] - 70.8) > 0.1
        or abs(min(_bors_gaps) - 94.5) > 0.1 or abs(max(_bors_gaps) - 96.8) > 0.1):
    raise RuntimeError(
        f"Refusing to build manuscript: severe-failure gap values diverged from Section 3.4 prose "
        f"(id=3067={by_rid[3067]['our_gap_pct']:.2f}%, id=95={by_rid[95]['our_gap_pct']:.2f}%, "
        f"Borssele={min(_bors_gaps):.2f}%--{max(_bors_gaps):.2f}%)"
    )
_bors_root_lbs = {}
for _rid_b in (58, 59, 60):
    _brs = _raw_merged[_rid_b].get("branches") or []
    _bors_root_lbs[_rid_b] = [b.get("safe_root_lb", b.get("root_lb", -1.0)) for b in _brs]
if any((not vs) or any(abs(v) > 1e-9 for v in vs) for vs in _bors_root_lbs.values()):
    raise RuntimeError(f"Refusing to build manuscript: Borssele root LP bound is no longer 0 ({_bors_root_lbs}); update Section 3.4 prose.")
n_closed = summary["n_closed"]
n_closed_farms = summary["n_closed_farms"]
n_dk_closed = summary["danish_closed"]
n_dk_total = summary["danish_total"]
n_other_closed = n_closed - n_dk_closed
n_no_primal = sum(1 for r in recs if r["our_obj"] is None)

arcs_by_rid = {rid: rm["best_arcs"] for rid, rm in _raw_merged.items() if rm.get("closed") and rm.get("best_arcs")}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "pdf.fonttype": 42,
})

# ------------------------------------------------------------------
# FIGURE 1: Generous title/subplot spacing, zero overlap!
# ------------------------------------------------------------------
def _signed_delta_str(pub_minus_ours, unit):
    # pub_minus_ours > 0 means ours is shorter (negative change); < 0 means ours is longer (positive change)
    return f"{-pub_minus_ours:+.1f} m {unit}"

fig1_rids = [
    (45865, f"(a) Horns Rev 1 (DK), T=80, k=5\n{by_rid[45865]['cumulative_runtime']:.1f} s vs {by_rid[45865]['pub_max_rt']/3600:.1f} h CPLEX ({_signed_delta_str(by_rid[45865]['pub_best_obj']-by_rid[45865]['our_obj'], 'obj')}, {_signed_delta_str(detours[45865]['d_post_len'], 'phys')}, Tier-1 Cert)"),
    (45840, f"(b) Race Bank.1_OSS (UK), T=91, k=6\n{by_rid[45840]['cumulative_runtime']:.1f} s vs {by_rid[45840]['pub_max_rt']/3600:.1f} h CPLEX ({_signed_delta_str(by_rid[45840]['pub_best_obj']-by_rid[45840]['our_obj'], 'obj')}, {_signed_delta_str(detours[45840]['d_post_len'], 'phys')})"),
    (36981, f"(c) Belwind (BE), T=55, k=8\n{by_rid[36981]['cumulative_runtime']:.1f} s vs {by_rid[36981]['pub_max_rt']/3600:.1f} h CPLEX ({_signed_delta_str(by_rid[36981]['pub_best_obj']-by_rid[36981]['our_obj'], 'obj')}, {_signed_delta_str(detours[36981]['d_post_len'], 'phys')})"),
    (35263, f"(d) Amrumbank West (DE), T=80, k=6\n{by_rid[35263]['cumulative_runtime']:.1f} s vs {by_rid[35263]['pub_max_rt']/3600:.1f} h CPLEX ({_signed_delta_str(by_rid[35263]['pub_best_obj']-by_rid[35263]['our_obj'], 'obj')}, {_signed_delta_str(detours[35263]['d_post_len'], 'phys')})"),
]
fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), dpi=200)
cmap = plt.get_cmap("tab20")
con = sqlite3.connect(DB)
for ax, (rid, title) in zip(axes.flat, fig1_rids):
    inst = export_instance_from_db(DB, rid)
    arcs = arcs_by_rid[rid]
    _ok_p, _rep_p = verify_primal(inst, arcs, check_exact_geometry=True)
    if (not _ok_p) or _rep_p["geom_crossings"] != 0 or abs(_rep_p["cost_float"] - by_rid[rid]["our_obj"]) > 1e-4:
        raise RuntimeError(f"Refusing to plot unverified/mismatched layout on rid={rid}: {_rep_p}")
    if rid in EXPECTED_CERT_RIDS:
        _cert_arcs = _load_json_strict(f"certs/cert_{rid}.json")["primal_arcs"]
        if arcs != _cert_arcs:
            raise RuntimeError(f"Refusing to plot rid={rid}: plotted arcs disagree with certified primal_arcs in certs/cert_{rid}.json")
    T = inst["T"]
    V = np.array(inst["VertexC"])
    rc_blob = con.execute("SELECT ro.coords FROM routeset r JOIN nodeset n ON r.nodes_id=n.digest JOIN rootset ro ON n.roots_id=ro.digest WHERE r.id=?", (rid,)).fetchone()[0]
    R_xy = np.load(io.BytesIO(rc_blob))
    origin = R_xy[0]
    Vk = (V - origin) / 1000.0
    Rk = (R_xy - origin) / 1000.0
    parent = {u: v for u, v in arcs}
    def get_feeder_id(u):
        cur = u
        while parent[cur] >= 0:
            cur = parent[cur]
        return cur
    feeders_sorted = sorted({get_feeder_id(u) for u in range(T)})
    f_color = {f: cmap(i % 20) for i, f in enumerate(feeders_sorted)}
    for u, v in arcs:
        col = f_color[get_feeder_id(u)]
        if v >= 0:
            ax.plot([Vk[u, 0], Vk[v, 0]], [Vk[u, 1], Vk[v, 1]], color=col, lw=1.4, zorder=2)
        else:
            ax.plot([Vk[u, 0], Rk[v + inst["R"], 0]], [Vk[u, 1], Rk[v + inst["R"], 1]],
                    color=col, lw=1.0, ls="--", alpha=0.75, zorder=1)
    ax.scatter(Vk[:, 0], Vk[:, 1], s=14, c="#1f2937", zorder=3, edgecolors="white", linewidths=0.3)
    ax.scatter(Rk[:, 0], Rk[:, 1], s=70, c="#dc2626", marker="s", zorder=4, edgecolors="black", linewidths=0.7)
    ax.set_title(title, pad=8)
    ax.set_xlabel("East–West offset from OSS (km)")
    ax.set_ylabel("North–South offset from OSS (km)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, ls=":", alpha=0.35)
con.close()
fig.tight_layout(pad=1.6, h_pad=2.0, w_pad=1.8)
fig.savefig("paper/fig1_layouts.pdf", bbox_inches="tight", metadata={"CreationDate": None})
plt.close(fig)

# ------------------------------------------------------------------
# FIGURE 2: Clean legend above plot, zero overlap with title or bars!
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 4.5), dpi=200)
labels = [f"{a['name'].replace('Amrumbank West','Amrumbank')}\n({a['topo'][:2]}, k={a['cap']})" for a in ablation]
x = np.arange(len(ablation))
opts_abl = [by_rid[a["rid"]]["our_obj"] if by_rid[a["rid"]]["closed"] else a["cplex_obj"] for a in ablation]
def pct_gap(val, opt):
    return (opt - val) / opt * 100.0
g_l0 = [pct_gap(a["L0_SCF"], o) for a, o in zip(ablation, opts_abl)]
g_l4 = [pct_gap(a["L4_2cyc_SA"], o) for a, o in zip(ablation, opts_abl)]
g_l5 = [pct_gap(a["L5_RCI_Ext"], o) for a, o in zip(ablation, opts_abl)]
g_cp = [pct_gap(a["cplex_bnd"], o) for a, o in zip(ablation, opts_abl)]

w = 0.19
ax.bar(x - 1.5*w, g_l0, w, label="L0: OptiWindNet SCF root LP", color="#cbd5e1", edgecolor="#475569", lw=0.6)
ax.bar(x - 0.5*w, g_cp, w, label="CPLEX 22.1.1 (3–6 h B&B bound)", color="#f97316", edgecolor="#9a3412", lw=0.6)
ax.bar(x + 0.5*w, g_l4, w, label="L4: Load-Idx + F-Disj + 2c/SA (0 nodes)", color="#3b82f6", edgecolor="#1d4ed8", lw=0.6)
ax.bar(x + 1.5*w, g_l5, w, label="L5: + Dynamic RCI & Ext Cuts (0 nodes)", color="#059669", edgecolor="#065f46", lw=0.6)

ax.set_ylabel("Dual Gap to Optimum / Incumbent (%)")
ax.set_title("1-Thread Root LP Gap (0 B&B Nodes) vs. Same-Row CPLEX 22.1.1 (3–6 h B&B)", pad=38)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.0)
ax.set_ylim(0, max(g_l0) * 1.12)
ax.legend(frameon=True, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
ax.grid(axis="y", ls=":", alpha=0.45)
fig.tight_layout()
fig.savefig("paper/fig2_ablation.pdf", bbox_inches="tight", metadata={"CreationDate": None})
plt.close(fig)

# ------------------------------------------------------------------
# FIGURE 3: Legend cleanly between title (pad=36) and axes (bbox_to_anchor=(0.5, 1.02)) — zero collision!
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.48})
pub_gaps = [r["pub_gap_pct"] for r in closed_recs]
cum_rts = [r["cumulative_runtime"] for r in closed_recs]
is_dk = [r["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt") for r in closed_recs]
for pg, rt, dk in zip(pub_gaps, cum_rts, is_dk):
    ax1.scatter(rt, pg, c=("#dc2626" if dk else "#2563eb"), marker=("D" if dk else "o"),
                s=34, alpha=0.88, edgecolors="black", linewidths=0.4)
ax1.scatter([], [], c="#dc2626", marker="D", s=34, edgecolors="black", lw=0.4, label=f"Danish farms ({n_dk_closed}/{n_dk_total} same-row >0.5%)")
ax1.scatter([], [], c="#2563eb", marker="o", s=34, edgecolors="black", lw=0.4, label=f"Other European farms ({n_other_closed} closed)")
ax1.set_xscale("log")
ax1.set_xlim(min(cum_rts) * 0.72, max(cum_rts) * 1.45)
ax1.set_ylim(0.25, 4.25)
ax1.set_xlabel("Our Cumulative Cold-Start Time to 0.00% Gap (s, log)")
ax1.set_ylabel("Published CPLEX 22.1.1 Same-Row Gap (%)")
ax1.set_title(f"(a) {n_closed} Open Offshore Wind Instances Closed to 0.00%", pad=36)
ax1.legend(fontsize=6.9, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True)
ax1.grid(True, which="both", ls=":", alpha=0.4)
ann_cfg = {
    45865: ((6, 24), "left"),
    45876: ((-4, -24), "left"),
    45840: ((-12, 26), "left"),
    36658: ((-16, 26), "right"),
    36981: ((-14, -2), "right"),
    45758: ((-12, 34), "right"),
}
for r in closed_recs:
    if r["rid"] in ann_cfg:
        lbl = f"{r['name']} k={r['cap']}"
        off, ha = ann_cfg[r["rid"]]
        ax1.annotate(
            lbl, (r["cumulative_runtime"], r["pub_gap_pct"]),
            textcoords="offset points", xytext=off, ha=ha, va="center", fontsize=6.0,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555", shrinkA=0, shrinkB=2.5),
        )

top_sp = sorted(closed_recs, key=lambda r: -(r["pub_max_rt"] / r["cumulative_runtime"]))[:12]
sp_vals = [r["pub_max_rt"] / r["cumulative_runtime"] for r in top_sp]
sp_lbls = [f"{r['name']} ({r['topology'][:2]}, k={r['cap']})" for r in top_sp]
y_pos = np.arange(len(top_sp))
bar_cols = ["#dc2626" if r["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt") else "#2563eb" for r in top_sp]
ax2.barh(y_pos, [v - 100.0 for v in sp_vals], left=100.0, color=bar_cols, edgecolor="black", lw=0.4, alpha=0.85)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(sp_lbls, fontsize=6.7)
ax2.invert_yaxis()
ax2.set_xscale("log")
ax2.set_xlabel("CPLEX 22.1.1 Wall Time / Our Cumulative Time (×, log)")
ax2.set_title("(b) Top 12 Wall-Clock Ratios (Cross-Hardware)", pad=36)
for i, v in enumerate(sp_vals):
    ax2.text(v * 1.08, i, f"{v:,.0f}×", va="center", fontsize=6.6)
ax2.set_xlim(left=100, right=max(sp_vals) * 2.7)
ax2.xaxis.set_major_locator(mticker.FixedLocator([100, 300, 1000, 3000]))
ax2.xaxis.set_major_formatter(mticker.FixedFormatter([r"$10^2$", r"$3\times 10^2$", r"$10^3$", r"$3\times 10^3$"]))
ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
ax2.grid(axis="x", which="both", ls=":", alpha=0.4)
fig.subplots_adjust(top=0.78, bottom=0.14, left=0.07, right=0.98, wspace=0.50)
fig.savefig("paper/fig3_gap_speedup.pdf", bbox_inches="tight", metadata={"CreationDate": None})
plt.close(fig)

def tex_escape(s):
    return s.replace("_", r"\_").replace("ø", r"\o{}").replace("Ø", r"\O{}").replace("é", r"\'{e}")

def fmt_int_tex(val):
    return f"{int(round(val)):,}".replace(",", "{,}")

def fmt_num_tex(val, dec=1):
    return f"{val:,.{dec}f}".replace(",", "{,}")

def fmt_sci_tex(val):
    s = f"{val:.2e}"
    mant, exp = s.split("e")
    return f"{mant}\\times 10^{{{int(exp)}}}"

def fmt_gap_pct(opt, bnd):
    if bnd > opt + 1e-5:
        raise RuntimeError(f"Invalid bound {bnd} > {opt}")
    val = (opt - bnd) / opt * 100.0
    if abs(val) < 1e-6:
        val = 0.0
    return f"{val:.2f}\\%"

# Dynamic exact metrics
abl_gains = [a["L5_RCI_Ext"] - a["cplex_bnd"] for a in ablation]
min_abl_gain, max_abl_gain = min(abl_gains), max(abl_gains)
scf_gaps_pct = [(o - a["L0_SCF"]) / o * 100.0 for a, o in zip(ablation, opts_abl)]
min_scf_gap, max_scf_gap = min(scf_gaps_pct), max(scf_gaps_pct)
rad_l1_frac = [(a["L1_LI"] - a["L0_SCF"]) / (o - a["L0_SCF"]) * 100.0
               for a, o in zip(ablation, opts_abl) if a["topo"] == "radial"]
min_rad_l1, max_rad_l1 = min(rad_l1_frac), max(rad_l1_frac)
l5_times = [a["L5_root_time_s"] for a in ablation]
min_l5_t, max_l5_t = min(l5_times), max(l5_times)
amr_l5_gain = next(a["L5_RCI_Ext"] - a["L4_2cyc_SA"] for a in ablation if a["rid"] == 35263)
rb6_l5_gain = next(a["L5_RCI_Ext"] - a["L4_2cyc_SA"] for a in ablation if a["rid"] == 45840)
rb6_l5_val = next(a["L5_RCI_Ext"] for a in ablation if a["rid"] == 45840)
anh_l4_gain = next(a["L4_2cyc_SA"] - a["L3_Cliq"] for a in ablation if a["rid"] == 45786)
scf_ctrl_own_gaps = [ctrl_scf[a["rid"]]["scf_highs_gap_pct"] for a in ablation]
scf_ctrl_opt_gaps = [(o - ctrl_scf[a["rid"]]["scf_highs_bnd"]) / o * 100.0 for a, o in zip(ablation, opts_abl)]
scf_closed_only_gaps = [100.0 * (by_rid[a["rid"]]["our_obj"] - ctrl_scf[a["rid"]]["scf_highs_bnd"]) / by_rid[a["rid"]]["our_obj"] for a in ablation if by_rid[a["rid"]]["closed"]]
scf_ctrl_nodes = [ctrl_scf[a["rid"]]["scf_highs_nodes"] for a in ablation]
top12_ratios = sorted([r["pub_max_rt"] / r["cumulative_runtime"] for r in closed_recs], reverse=True)[:12]
top12_min, top12_max = min(top12_ratios), max(top12_ratios)
abl_closed_times = [by_rid[a["rid"]]["cumulative_runtime"] for a in ablation if by_rid[a["rid"]]["closed"]]
min_abl_closed_t, max_abl_closed_t = min(abl_closed_times), max(abl_closed_times)
amr6_b = by_rid[35263]["branches"]
amr6_t0, amr6_t1, amr6_tot = amr6_b[0]["runtime"], amr6_b[1]["runtime"], by_rid[35263]["cumulative_runtime"]
def _fmt_rerun(rid):
    r = by_rid[rid]
    ct = r["cumulative_runtime"]
    rt_ratio = r["pub_max_rt"] / ct
    return f"${ct:.1f}$\\,s, ${rt_ratio:.0f}\\times$"


n_total = summary["n_total"]
n_beat_dual = summary["n_beat_dual"]
n_fail_dual = n_total - n_beat_dual
n_primal_better = summary["n_beat_primal"]
n_primal_equal = summary["n_equal_primal"]
n_primal_worse = summary["n_worse_primal"]

# Dynamic Belwind branched k=9 (ID 22174) controlled SCF comparison
_b9_pub = by_rid[22174]["pub_best_obj"]
_b9_scf_bnd = ctrl_scf[22174]["scf_highs_bnd"]
_b9_our_bnd = by_rid[22174]["our_bnd"]
bel9_scf_gap_s = f"{(_b9_pub - _b9_scf_bnd) / _b9_pub * 100.0:.2f}"
bel9_our_gap_s = f"{(_b9_pub - _b9_our_bnd) / _b9_pub * 100.0:.2f}"
bel9_dbnd_s = fmt_num_tex(_b9_our_bnd - _b9_scf_bnd, 1)

# Dynamic Honest Limitations dual-bound failure lists
_fail_recs = [r for r in recs if r["our_bnd"] <= r["pub_best_bnd"] + 1e-4]
_fail_br = [r for r in _fail_recs if r["topology"] == "branched"]
_fail_rad = [r for r in _fail_recs if r["topology"] == "radial"]
n_fail_br = len(_fail_br)
n_fail_rad = len(_fail_rad)
def _group_fail_list(items, show_extra=False):
    from collections import OrderedDict
    grp = OrderedDict()
    for r in sorted(items, key=lambda x: (x["T"], x["name"], x["cap"])):
        grp.setdefault((r["name"], r["T"], r["R"]), []).append(r)
    parts = []
    for (nm, T_v, R_v), rs in grp.items():
        ks = ",".join(str(x["cap"]) for x in rs)
        t_str = f"$T={T_v}, R={R_v}$" if R_v > 1 else (f"$T={T_v}$, China" if nm == "Laoting Bodhi Island" else f"$T={T_v}$")
        if show_extra and nm == "Amrumbank West" and any(x["rid"] == 22166 for x in rs):
            x22 = next(x for x in rs if x["rid"] == 22166)
            beat_c = x22["our_bnd"] - x22["cplex_bnd"]
            miss_g = x22["pub_best_bnd"] - x22["our_bnd"]
            t_str = rf"$T={T_v}$, beating CPLEX 6\,h by $+{beat_c:.1f}$\,m while trailing Gurobi 12.0's 1\,h bound by ${miss_g:.2f}$\,m"
        parts.append(rf"\emph{{{tex_escape(nm)}}} $k={ks}$ ({t_str})")
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + ", and " + parts[-1]
    return parts[0] if parts else "none"
fail_br_tex = _group_fail_list(_fail_br, show_extra=True)
fail_rad_tex = _group_fail_list(_fail_rad, show_extra=False)
_br_ge7_t80 = [r for r in recs if r["topology"] == "branched" and r["cap"] >= 7 and r["T"] >= 80]
_fail_br_ge7_t80 = [r for r in _br_ge7_t80 if r["our_bnd"] <= r["pub_best_bnd"] + 1e-4]
_beat_br_ge7_t80 = [r for r in _br_ge7_t80 if r["our_bnd"] > r["pub_best_bnd"] + 1e-4]
br_ge7_ratio_s = f"{len(_fail_br_ge7_t80)}/{len(_br_ge7_t80)}"
_b_items = [rf"\emph{{{tex_escape(r['name'])}}} $k={r['cap']}$" for r in _beat_br_ge7_t80]
br_ge7_beat_tex = (", ".join(_b_items[:-1]) + (", and " if len(_b_items) > 2 else " and ") + _b_items[-1]) if len(_b_items) > 1 else (_b_items[0] if _b_items else "none")
_sev_br = [r for r in _fail_br if r["our_gap_pct"] is not None and r["our_gap_pct"] >= 50.0]
n_sev_br = len(_sev_br)
sev_min_s = f"{min(r['our_gap_pct'] for r in _sev_br):.1f}" if _sev_br else "0.0"
sev_max_s = f"{max(r['our_gap_pct'] for r in _sev_br):.1f}" if _sev_br else "0.0"

# Table 1 (all 30 closed)
t1_rows = []
for r in closed_recs:
    cum_t = r["cumulative_runtime"]
    ratio = r["pub_max_rt"] / cum_t
    dobj = r["pub_best_obj"] - r["our_obj"]
    dobj_s = f"\\textbf{{$-${dobj:.2f}}}" if dobj > 0.01 else "$0.00$"
    dt = detours[r["rid"]]
    dlen = dt["d_post_len"]
    if dlen > 0.01:
        dlen_s = f"\\textbf{{$-${dlen:.1f}}}"
    elif dlen < -0.01:
        dlen_s = f"$+${-dlen:.1f}"
    else:
        dlen_s = "$0.0$"
    cert_mark = r"$^{\dagger}$" if any(c["rid"] == r["rid"] for c in certs) else ""
    rerun_mark = r"$^{\ast}$" if r.get("rerun_in_phaseB") else ""
    cross_mark = r"$^{\ddagger}$" if str(r["rid"]) in dba["cross_topo_sub05"] else ""
    dk_tag = "DK" if r["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt") else (
        "BE" if r["name"] == "Belwind" else (
        "FR" if r["name"] == "Tréport" else (
        "DE" if r["name"] in ("Amrumbank West", "Baltic 2", "Meerwind") else "UK")))
    t1_rows.append(
        f"{r['rid']} & {tex_escape(r['name'])}{cert_mark}{cross_mark} & {dk_tag} & {r['T']} & {r['topology'][:3]}. & {r['cap']} "
        f"& {r['pub_best_obj']:,.2f} & {r['pub_gap_pct']:.2f}\\% & {r['pub_max_rt']/3600.0:.1f}\\,h "
        f"& {r['our_obj']:,.2f} & {dobj_s} & {dlen_s} & {cum_t:.1f}\\,s{rerun_mark} & {ratio:,.0f}$\\times$ \\\\"
    )
table1_body = "\n".join(t1_rows)

# Table 2
t2_rows = []
for a in ablation:
    opt = by_rid[a["rid"]]["our_obj"] if by_rid[a["rid"]]["closed"] else a["cplex_obj"]
    cs = ctrl_scf[a["rid"]]
    ours_g = f"{fmt_gap_pct(opt, by_rid[a['rid']]['our_bnd'])} ({by_rid[a['rid']]['total_runtime']:.1f}\\,s)"
    scf_dual_opt = fmt_gap_pct(opt, cs["scf_highs_bnd"])
    scf_own = f"{cs['scf_highs_gap_pct']:.2f}\\%"
    t2_rows.append(
        f"{tex_escape(a['name'])} & {a['topo'][:3]}. & {a['cap']} "
        f"& {fmt_gap_pct(opt, a['L0_SCF'])} "
        f"& {fmt_gap_pct(opt, a['L1_LI'])} "
        f"& {fmt_gap_pct(opt, a['L2_Fdisj'])} "
        f"& {fmt_gap_pct(opt, a['L3_Cliq'])} "
        f"& {fmt_gap_pct(opt, a['L4_2cyc_SA'])} "
        f"& {fmt_gap_pct(opt, a['L5_RCI_Ext'])} ({a['L5_root_time_s']:.1f}\\,s) "
        f"& {fmt_gap_pct(opt, a['cplex_bnd'])} "
        f"& {scf_dual_opt} ({scf_own}) "
        f"& {ours_g} \\\\"
    )
table2_body = "\n".join(t2_rows)

# Table 3
t3_rows = []
for c in sorted(certs, key=lambda x: (0 if x["name"] in ("Horns Rev 1", "Rødsand 2", "Anholt") else 1, x["name"], x["topology"], x["cap"])):
    dobj = c["pub_best_obj"] - c["ub_exact"]
    dobj_s = f"$-${dobj:.2f}\\,m" if dobj > 0.01 else "$0.00$\\,m"
    f_lim = r"$\infty$" if c["max_f"] is None else (r"$\min\!+\!1$" if c["max_f"] == c["min_f"] + 1 else str(c["max_f"]))
    t3_rows.append(
        f"{c['rid']} & {tex_escape(c['name'])} & {c['topology'][:3]}. & {c['cap']} & {f_lim} "
        f"& {c['pub_gap_pct']:.2f}\\% & {c['ub_exact']:,.4f} & {dobj_s} "
        f"& {c['dual_leaves']} & ${fmt_sci_tex(c['abs_gap_m'])}$\\,m & \\texttt{{{c['instance_sha256'][:10]}}} \\\\"
    )
table3_body = "\n".join(t3_rows)

# Table 4 (all unclosed with >=50% combined gap reduction — now 12 including Belwind k=10!)
t4_rows = []
non_closed_top = []
for r in recs:
    if r["closed"]:
        continue
    best_p = r["pub_best_obj"] if r["our_obj"] is None else min(r["pub_best_obj"], r["our_obj"])
    eff_gap = (best_p - r["our_bnd"]) / best_p * 100.0
    red = (1.0 - eff_gap / r["pub_gap_pct"]) * 100.0
    if red >= 50.0:
        non_closed_top.append((red, eff_gap, r))
non_closed_top.sort(key=lambda x: -x[0])
min_top_red = min((x[0] for x in non_closed_top), default=0.0)
max_top_red = max((x[0] for x in non_closed_top), default=0.0)
def _fmt_gap_ex(rid):
    rr = by_rid[rid]
    bp = rr["pub_best_obj"] if rr["our_obj"] is None else min(rr["pub_best_obj"], rr["our_obj"])
    eg = (bp - rr["our_bnd"]) / bp * 100.0
    db = rr["our_bnd"] - rr["pub_best_bnd"]
    return rf"${rr['pub_gap_pct']:.2f}\% \to {eg:.2f}\%$, $+{fmt_num_tex(db, 1)}$\,m dual bound"
for red, eff_gap, r in non_closed_top:
    if r["our_obj"] is None:
        dobj_s = "---"
        cold_gap_s = "---"
    else:
        dobj = r["pub_best_obj"] - r["our_obj"]
        dobj_s = f"\\textbf{{$-${dobj:,.2f}}}" if dobj > 0.01 else ("$0.00$" if abs(dobj) <= 0.01 else f"$+${-dobj:,.1f}")
        cold_gap_s = f"{r['our_gap_pct']:.2f}\\%"
    dbnd = r["our_bnd"] - r["pub_best_bnd"]
    t4_rows.append(
        f"{r['rid']} & {tex_escape(r['name'])} & {r['T']} & {r['topology'][:3]}. & {r['cap']} "
        f"& {r['pub_gap_pct']:.2f}\\% & {cold_gap_s} & {eff_gap:.2f}\\% & $-${red:.1f}\\% "
        f"& $+${dbnd:,.1f} & {dobj_s} & {r['cumulative_runtime']:.0f}\\,s \\\\"
    )
table4_body = "\n".join(t4_rows)
n_top_red = len(non_closed_top)

# Table 5
imp_rids = [d["rid"] for d in sorted(detours.values(), key=lambda x: (-x["d_obj"], x["rid"])) if d["d_obj"] > 0.01]
n_imp_detours = len(imp_rids)
n_total_detours = len(detours)
shorter_same = [d for d in sorted(detours.values(), key=lambda x: (-x["d_post_len"], x["rid"])) if d["our_post_len"] < d["db_same_topo_min_len"] - 1e-3]
shorter_any = [d for d in shorter_same if d["our_post_len"] < d["db_any_topo_min_len"] - 1e-3]
shorter_new = [d for d in shorter_same if d["rid"] != 128]
n_shorter_same = len(shorter_same)
n_shorter_new = len(shorter_new)
top_short = shorter_same[0]
top_short_len_s = f"{top_short['d_post_len']:,.2f}"
top_short_name_s = tex_escape(top_short["name"])
_num_words = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
n_shorter_new_word = _num_words.get(n_shorter_new, str(n_shorter_new))
n_shorter_any_word = _num_words.get(len(shorter_any), str(len(shorter_any)))
def _fmt_short_item(d):
    nm = tex_escape(d["name"])
    extra = ""
    if d["rid"] in (33027, 36981):
        extra = rf", $-${d['d_obj']:,.2f}\,m MILP obj" if d["rid"] == 33027 else rf", $-${d['d_obj']:,.2f}\,m obj"
    elif d["our_D"] == 0:
        extra = ", $D=0$"
    return rf"\emph{{{nm}}} {d['topology']} $k={d['cap']}$ ($-${fmt_num_tex(d['d_post_len'], 2)}\,m physical{extra})"
_new_items = [_fmt_short_item(d) for d in shorter_new]
shorter_new_list_tex = (", ".join(_new_items[:-1]) + ", and " + _new_items[-1]) if len(_new_items) > 1 else (_new_items[0] if _new_items else "")
shorter_any_list_tex = " and ".join(rf"\emph{{{tex_escape(d['name'])}}} $k={d['cap']}$" for d in shorter_any)
scf_max_diff_tex = fmt_sci_tex(scf_match["max_abs_diff_m"])
t5_rows = []
for rid in imp_rids:
    d = detours[rid]
    status_s = "Closed" if d["closed"] else "Open"
    dobj_s = f"$-${d['d_obj']:,.2f}"
    dlen = d["d_post_len"]
    dlen_s = f"\\textbf{{$-${dlen:,.2f}}}" if dlen > 0.01 else f"$+${-dlen:,.2f}"
    beats_same = "Yes" if d["our_post_len"] < d["db_same_topo_min_len"] - 1e-3 else "No"
    beats_any = "Yes" if d["our_post_len"] < d["db_any_topo_min_len"] - 1e-3 else "No"
    t5_rows.append(
        f"{rid} & {tex_escape(d['name'])} & {d['topology'][:3]}. & {d['cap']} & {status_s} "
        f"& {d['pub_exact_obj']:,.2f} & {d['our_obj']:,.2f} & {dobj_s} "
        f"& {d['pub_exact_len']:,.2f} & {d['our_post_len']:,.2f} & {dlen_s} & {d['our_D']} & {beats_same} / {beats_any} \\\\"
    )
table5_body = "\n".join(t5_rows)

tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.82in]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{microtype}
\usepackage{array}
\usepackage{adjustbox}
\usepackage[skip=4pt]{caption}
\sloppy

\hypersetup{
  colorlinks=true,
  linkcolor=blue!60!black,
  citecolor=blue!60!black,
  urlcolor=blue!60!black,
  pdftitle={Closing Open Offshore Wind Cable-Routing Benchmarks via Polyhedral Load-Indexed Cut-and-Branch and Exact Rational Dual Certification},
  pdfauthor={Anders Houlberg}
}

\newtheorem{theorem}{Theorem}
\newtheorem{proposition}[theorem]{Proposition}
\newtheorem{corollary}[theorem]{Corollary}
\theoremstyle{remark}
\newtheorem{remark}{Remark}

\title{\Large\textbf{Closing Open Offshore Wind Cable-Routing Benchmarks\\
via Polyhedral Load-Indexed Cut-and-Branch and\\
Exact Rational Dual Certification}}
\author{Anders Houlberg\\
\small Research Lead, Ainders (with Joan, Anton, and Gemini --- Published by Ainders)}
\date{December 22, 2026}

\begin{document}
\maketitle

\begin{abstract}
DTU Wind Energy's \texttt{OptiWindNet RouteSets} database (release \texttt{26.12-v5}) contains 255 distinct non-augmented offshore wind cable-routing instances (across 36 geometries) whose published same-row optimality gap exceeds $0.5\%$ after 3--6\,h of CPLEX 22.1.1 (\texttt{mip\_gap=0.005}) or 1\,h of Gurobi 12.0. The bottleneck is \texttt{OptiWindNet}'s compact single-commodity flow (SCF) formulation, which lacks load-indexed disaggregation, load-layered 2-cycle elimination, load-partition cuts, and rounded capacity inequalities.

Building on load-indexed capacitated spanning-tree and $q$-route formulations~\cite{christofides1981,gouveia1995,uchoa2008}, we implement a polyhedral Cut-and-Branch solver combining feeder-count disjunction with minimum feeder-load fixing, exact 2-cycle-free radial balance, branched superadditive node and arc-dominance cuts, and root separation of rounded and extended capacity cuts. In a controlled same-hardware benchmark on 10 flagship instances (Apple M4 Max, 4 threads, cold-start HiGHS 1.16.1~\cite{huangfu2018}), a verified SCF re-implementation closes $""" + f"{n_scf_closed}/{len(ablation)}" + r"""$ within 120\,s ($""" + f"{min(scf_ctrl_opt_gaps):.2f}\\%" + r"""$--$""" + f"{max(scf_ctrl_opt_gaps):.2f}\\%" + r"""$ dual gaps to optimum or best published incumbent; $""" + f"{min(scf_closed_only_gaps):.2f}\\%" + r"""$--$""" + f"{max(scf_closed_only_gaps):.2f}\\%" + r"""$ across the """ + str(n_ctrl_closed) + r""" closed instances), whereas our formulation closes $""" + f"{n_ctrl_closed}/{len(ablation)}" + r"""$ in $""" + f"{min_abl_closed_t:.1f}" + r"""$\,s--$""" + f"{max_abl_closed_t:.1f}" + r"""$\,s and beats same-row 3--6\,h CPLEX dual bounds on $10/10$ at the root LP alone ($""" + f"{min_l5_t:.2f}" + r"""$\,s--$""" + f"{max_l5_t:.2f}" + r"""$\,s). Across a complete purposive suite of \textbf{67 distinct open instances} spanning 24 built/planned farms (66 CPLEX-only, 1 CPLEX+Gurobi; all 67 published CPLEX runs warmstarted), we close \textbf{""" + str(n_closed) + r""" instances} across """ + str(n_closed_farms) + r""" European farms (""" + str(n_closed_unmod) + r""" unmodified-site, """ + str(n_closed_1oss) + r""" \texttt{.1\_OSS} variants) to $0.00\%$ gap under each instance's exact database feeder limit---including all """ + str(n_dk_closed) + r""" same-row open Danish instances (""" + f"{n_cross_all}/{n_closed}" + r""" overall and """ + f"{n_cross_dk}/{n_dk_closed}" + r""" Danish strictly $>0.5\%$ even against cross-topology branched bounds)---with cumulative cross-hardware wall-clock ratios of $""" + f"{fmt_int_tex(summary['min_cum_ratio_closed'])}{{\\times}}" + r"""$--$""" + f"{fmt_int_tex(summary['max_cum_ratio_closed'])}\\times" + r"""$ (median $""" + f"{summary['median_cum_ratio_closed']:.0f}\\times" + r"""$). Seven closures carry solver-free exact rational Neumaier--Shcherbina B\&B dual-bound certificates verified under \texttt{python3 -O} to gap $\mathrm{UB}-\mathrm{LB} \in [""" + fmt_sci_tex(min_cert_gap) + r""", """ + fmt_sci_tex(max_cert_gap) + r"""]$\,m (strictly distinguishing positive-tolerance bound certification from zero-gap exact optimality). Routing all """ + str(n_total_detours) + r""" closed or improved-objective solutions through \texttt{PathFinder} (\texttt{validate\_routeset}: $0$ errors) yields """ + str(n_shorter_same) + r""" crossing-free physical networks strictly shorter than every same-topology database entry (up to """ + top_short_len_s + r"""\,m shorter on \emph{""" + top_short_name_s + r"""}), while transparently documenting """ + str(n_longer_det) + r""" closures with longer post-detour lengths.
\end{abstract}

\section{Introduction and Exact Scope}

Inter-array collection systems represent a major capital-expenditure component of offshore wind farms. In the Wind-Farm Cable-Routing Problem (WFCRP)~\cite{bauer2015,pillai2015,fischetti2018,cazzaro2022,alencar2026ejor}, $T$ wind turbine generators (WTGs) are connected to $R$ offshore substations (OSS) via a forest of radial paths or branched trees such that each feeder carries at most $k$ turbines and total cable length is minimized without cable crossings. Bauer and Lysgaard~\cite{bauer2015} first modeled radial layout design as a planar open vehicle routing problem, Pillai et al.~\cite{pillai2015} incorporated seabed obstacles via MILP, and Fischetti and Pisinger~\cite{fischetti2018} and Cazzaro and Pisinger~\cite{cazzaro2022} developed branch-and-cut and matheuristic frameworks incorporating power losses and obstacles.

DTU Wind and Energy Systems released \texttt{OptiWindNet}~\cite{alencar2026ejor} and the \texttt{OptiWindNet RouteSets} database~\cite{alencar2026wes,alencar2026zenodo} (release \texttt{26.12-v5}, uncompressed SQLite file MD5 \texttt{780e1dc9\allowbreak df1d57b6\allowbreak 641d5d04\allowbreak afe2f4ed}, CC-BY-4.0), which decouples topological routing over an expanded constrained Delaunay triangulation $A$ from post-hoc feeder detouring (\texttt{feeder\_route = segmented}). Across all non-augmented entries in \texttt{RouteSets} v5, \textbf{255 distinct deduplicated instances} carry a published same-row optimality gap exceeding $0.5\%$. CPLEX 22.1.1 runs used \texttt{mip\_gap = 0.005}, so most database entries at $\le 0.50\%$ terminated upon reaching that tolerance rather than proven $0.00\%$ optimality (52 of 2,106 non-augmented CPLEX rows reached $\approx 0\%$ gap with status \texttt{optimal}, e.g., IDs~185, 186, 188); Gurobi 12.0 runs on non-augmented geometries used a 1\,h time limit, and 6 of the 7 open Gurobi rows used \texttt{mip\_gap = 0.04} (including 3 Gurobi-only open instances outside our 67-instance suite: \emph{Borssele.1\_OSS} $k=8$, \emph{Gwynt y Mor.1\_OSS} $k=6$, and \emph{London Array.1\_OSS} $k=6$). By site category, these 255 instances span \textbf{36 distinct geometries}: \textbf{122 instances on 23 unmodified built/planned wind farms}, \textbf{105 instances on 9 modified single-substation or solid-border variants} (\texttt{.1\_OSS} / \texttt{.solid}), and \textbf{28 instances on 4 hypothetical literature sites} (\texttt{Cazzaro-2022G-*}, \texttt{Yi-2019*}), with the largest database-wide gaps reaching $4.96\%$ on \emph{Hornsea One.1\_OSS}, $4.50\%$ on \emph{Belwind}, $4.39\%$ on \emph{London Array} (branched $k=10$), $3.21\%$ on \emph{Hornsea Two West}, $2.82\%$ on \emph{Cazzaro-2022G-210.solid.1\_OSS}, $2.77\%$ on \emph{London Array.1\_OSS}, and $2.55\%$ on \emph{Borssele.1\_OSS}. Among Danish offshore wind farms in the database, \emph{Horns Rev 2}, \emph{Horns Rev 3}, \emph{Kriegers Flak A}, \emph{Kriegers Flak B}, \emph{Nysted}, and \emph{Thor} terminated at $\le 0.50\%$, leaving 10 instances across \emph{Horns Rev 1} (5), \emph{R\o{}dsand 2} (1), and \emph{Anholt} (4) with same-row gap $>0.5\%$.

\paragraph{Exact Methodological Boundaries.}
\begin{enumerate}
\item \textbf{Model fidelity, feeder limits, and pre-/post-detour separation:} Optimality claims apply strictly to the exact \texttt{OptiWindNet} MILP (reference checkout commit \texttt{664de870}) over the expanded Delaunay candidate graph $A$ from \texttt{make\_planar\_\allowbreak embedding}, with \texttt{feeder\_route = segmented}, \texttt{balanced = 0}, unit inflows, crossing list \texttt{edgeset\_edgeXing\_iter(\allowbreak A.graph['diagonals'])}, and each database instance's exact feeder upper bound $F_{\max}$. Crucially, \textbf{all """ + str(n_closed_rad) + r""" closed radial instances} (including Tier-1 certificate \emph{Tr\'eport} ID~34351) enforce the database constraint \texttt{max\_feeders = "min+1"} ($F \le F_{\min}+1$), whereas all """ + str(n_closed_br) + r""" closed branched instances (\emph{Horns Rev 1} IDs~105 and~128) have unbounded $F_{\max}=\infty$. On """ + str(n_fmin2_pruned) + r""" of the """ + str(n_fmin2_rad) + r""" closed radial instances, the $F \ge F_{\min}+2$ root LP bound already prunes larger feeder counts (verified in \texttt{src/check\_fmin2\_pruning.py}, \texttt{fmin2\_pruning\_check.json}), while on """ + str(n_fmin2_unpruned) + r""" (IDs~""" + fmin2_unpruned_ids_tex + r""") the base $F \ge F_{\min}+2$ root LP alone does not prune higher feeder counts, so optimality is established under the database constraint \texttt{max\_feeders = "min+1"}. Under \texttt{segmented} routing, the native MILP enforces the Delaunay diagonal conflict list \texttt{edgeset\_edgeXing\_iter(A.graph['diagonals'])} on terminal edges while straight feeders may cross terminal edges and are detoured afterward by \texttt{PathFinder}; because the native diagonal list omits occasional non-diagonal straight-segment intersections (e.g., on \emph{Hornsea One} ID~95 the diagonal list omits the crossing pair $(48,54)$--$(51,57)$), we separate native MILP feasibility, independent straight-segment exact rational intersection checking (0 crossings on all 7 Tier-1 certificates and all 30 closures), and contour-aware \texttt{PathFinder} physical geometry; we report both pre-detour MILP objectives (\texttt{routeset.objective}) and \texttt{PathFinder}-routed physical crossing-free lengths (\texttt{routeset.length}, validated via \texttt{validate\_routeset}) for all """ + str(n_total_detours) + r""" closed or improved-objective solutions.
\item \textbf{Same-row vs.\ cross-topology published bounds:} Because every radial network is also a valid branched network, the published branched CPLEX dual bound on the same $(\text{nodes\_id}, k)$ is also a valid lower bound for radial (assuming identical $A$). Checking cross-topology bounds brings 3 of our 28 closed radial instances to $\le 0.50\%$ prior gap---\emph{Horns Rev 1} $k=7$ ($0.342\%$), \emph{Race Bank.1\_OSS} $k=6$ ($0.396\%$), and \emph{R\o{}dsand 2} $k=6$ ($0.500\%$)---leaving \textbf{27/30} (and \textbf{8/10 Danish}) strictly $>0.5\%$ even against cross-topology bounds, while all 30 are closed to $0.00\%$.
\item \textbf{Tier-1 vs.\ Tier-2 certification:} Following verified integer-programming practice~\cite{neumaier2004,cheung2017}, we distinguish \textbf{Tier-1 solver-free exact rational certificates} (7 instances whose entire B\&B tree is verified in pure Python \texttt{Fraction} arithmetic under \texttt{python3 -O} with zero trust in HiGHS) from \textbf{Tier-2 HiGHS closures} (23 instances solved to \texttt{mip\_rel\_gap=0, mip\_abs\_gap=1e-6} with independent exact rational primal verification and exact rational root-LP dual bounds).
\item \textbf{Baseline provenance and warmstarts:} Across our 67-instance suite, 66 instances have \texttt{MILP.pyomo.cplex} (CPLEX 22.1.1, 3--6\,h) as their sole exact baseline and 1 (\emph{Amrumbank West} branched $k=11$, ID~22166) has both CPLEX 22.1.1 (6\,h) and Gurobi 12.0 (1\,h, tighter bound). Every published CPLEX baseline in our 67-instance suite was warmstarted (\textbf{56 from \texttt{baselines.hgs}} and \textbf{11 from \texttt{OBEW}}; elsewhere in the 255-instance database, 18 CPLEX rows omit warmstart metadata), whereas all our benchmark HiGHS runs start 100\% cold. Thread counts are recorded for 56/67 CPLEX baselines (12 or 24 threads; 11 omit \texttt{threads}), and 18 come from earlier \texttt{OptiWindNet} builds (49 from \texttt{v0.1.4-14}, 18 from \texttt{interarray-0.0.1-*}). Reconstructing $A$ from \texttt{RouteSets} v5 reproduces \texttt{routeset.objective} to $<10^{-4}$\,m on \textbf{59/67} stored layouts; 8 rows (IDs~105, 95, 3057, 22170, 32580, 36971, 40467, 45866) store a layout whose pre-detour cost is $2.4$--$687.6$\,m higher than \texttt{routeset.objective} (recorded in \texttt{misc['pool\_entry']} for IDs~32580, 36971, 40467, 45866; unannotated in \texttt{misc} for the other four). Cross-hardware wall-clock ratios use our \emph{cumulative} Phase~A+B benchmark time and are complemented by a controlled same-hardware, same-solver, same-4-thread HiGHS 1.16.1 benchmark.
\end{enumerate}

\section{Polyhedral Formulation and Exact Certification}

Let $T_0=\{0,\dots,T-1\}$ and $R_0=\{-R,\dots,-1\}$ be terminals and substations, $E_T \subseteq \binom{T_0}{2}$ undirected terminal edges of $A$ with lengths $c_{uv}>0$, $d_{ur}>0$ root distances, $k \in \mathbb{Z}_{\ge 2}$ capacity, $F_{\min}=\lceil T/k\rceil$, $F_{\max} \in \mathbb{Z}_{\ge F_{\min}} \cup \{\infty\}$, and $\mathcal{X}$ terminal-edge crossing sets. A feasible network selects directed arcs $x_{uv} \in \{0,1\}$ oriented toward roots so every $u \in T_0$ has out-degree $1$, each subtree has size $\le k$, total feeders $F \in [F_{\min}, F_{\max}]$, at most one edge is active per $X \in \mathcal{X}$, and (if \texttt{radial}) every $u \in T_0$ has in-degree $\le 1$.

\paragraph{Why SCF Fails.}
\texttt{OptiWindNet}'s \texttt{make\_min\_\allowbreak length\_model} pairs $x_{uv} \in \{0,1\}$ (with $x_{uv}+x_{vu}\le 1$) and continuous single-commodity flow $f_{uv} \in [x_{uv}, (k-1)x_{uv}]$ (or $[x_{ur}, kx_{ur}]$ on feeders). Because its LP relaxation lacks integer ceiling rounding ($\lceil |S|/k \rceil$) on subset outflows, load-layered 2-cycle elimination, and load-partition cuts, it suffers $""" + f"{min_scf_gap:.2f}\\%\\text{{--}}{max_scf_gap:.2f}\\%" + r"""$ root LP gaps on flagship Northern European offshore wind farms (Table~\ref{tab:ablation}).

\subsection{Feeder-Count Disjunction and Load-Indexed Models}

\begin{theorem}[Feeder-Count Disjunction and Minimum Feeder Load]\label{thm:fdisj}
Partition feasible feeder counts into disjoint intervals covering $[F_{\min}, F_{\max}]$ (specifically $F=F_{\min}$, $F=F_{\min}+1$, and $F \ge F_{\min}+2$ when $F_{\max}=\infty$). In any branch with finite upper bound $F \le F_{\mathrm{ub}}$, every active feeder carries load
\begin{equation}
q_{ur} \;\ge\; \ell(F_{\mathrm{ub}}) \;:=\; \max\!\bigl(1,\; T - (F_{\mathrm{ub}} - 1)k\bigr).
\end{equation}
\end{theorem}
\begin{proof}
Let active feeder loads be $q_1,\dots,q_F \in \{1,\dots,k\}$ with $\sum_{j=1}^F q_j = T$ and $F \le F_{\mathrm{ub}}$. For any $i$, $\sum_{j\neq i} q_j \le (F-1)k \le (F_{\mathrm{ub}}-1)k$, hence $q_i \ge \max(1, T-(F_{\mathrm{ub}}-1)k) = \ell(F_{\mathrm{ub}})$. Fixing $y_{ur}^q = 0$ for $q < \ell(F_{\mathrm{ub}})$ is valid.
\end{proof}

\begin{proposition}[Nearest-Root Reduction]\label{prop:nearest}
Under \texttt{feeder\_route = segmented}, \texttt{balanced = 0}, and absence of per-substation feeder or load limits, restricting each terminal $u$ to $r^*(u) \in \arg\min_{r \in R_0} d_{ur}$ preserves the exact optimal value.
\end{proposition}
\begin{proof}
Feeders do not enter $\mathcal{X}$ and no constraint distinguishes roots; redirecting any feeder $(u,r)$ to $(u,r^*(u))$ preserves feasibility without increasing cost. (\texttt{OptiWindNet} applies an equivalent reduction in \texttt{\_core.py}; it removes columns only when $R \ge 2$, whereas all 30 closed instances have $R=1$.)
\end{proof}

Following the load-indexed and hop-indexed spanning-tree literature~\cite{gouveia1995,gouveia1998,uchoa2008}, introduce binary variables $y_{uv}^q$ ($q \in \{1,\dots,k-1\}$) for directed terminal arcs and $y_{u,-1}^q$ ($q \in \{\ell(F_{\mathrm{ub}}),\dots,k\}$) for nearest-root feeders indicating that arc $(u,v)$ carries exact subtree load $q$, linked via $x_{uv} = \sum_q y_{uv}^q$, $x_{uv}+x_{vu}\le 1$, and $Y_u^q := \sum_{v \in N(u)} y_{uv}^q + y_{u,-1}^q$ (with $y_{uv}^k \equiv 0$ for $v \in T_0$). We also enumerate maximal crossing cliques $\mathcal{C}$ of the conflict graph induced by $\mathcal{X}$ via Bron--Kerbosch, imposing $\sum_{\{u,v\} \in C} (x_{uv}+x_{vu}) \le 1$.

\begin{theorem}[Exact 2-Cycle-Free Radial Layered Polytope~\cite{christofides1981}]\label{thm:radial}
For \texttt{topology = radial}, the constraints
\begin{align}
\sum_{q=1}^k Y_u^q &= 1 && \forall u \in T_0, \label{eq:rad1}\\
\sum_{w \in N(u)} y_{wu}^{q-1} &= Y_u^q && \forall u \in T_0,\; q \in \{2,\dots,k\}, \label{eq:rad2}\\
y_{vu}^{q-1} + y_{uv}^q &\le Y_u^q && \forall \{u,v\} \in E_T \text{ (both ordered pairs } (u,v),(v,u)\text{)},\; q \in \{2,\dots,k-1\}, \label{eq:rad3}
\end{align}
define an exact compact LP representation of classical 2-cycle-free $q$-routes~\cite{christofides1981} on $A$.
\end{theorem}
\begin{proof}
In a radial path, a terminal receiving load $q-1$ from a unique predecessor outputs load $q$, giving~\eqref{eq:rad1}--\eqref{eq:rad2} and implying in-degree $\le 1$. At each $(u,q)$, decomposing incoming supply $\{y_{wu}^{q-1}\}_{w \in N(u)}$ into outgoing demand $\{y_{uv}^q\}_{v \in N(u)} \cup \{y_{u,-1}^q\}$ without 2-cycles $(v \to u \to v)$ is a fractional bipartite transportation problem where each source $v$ has at most one forbidden sink (itself). By the fractional max-flow/transportation Hall condition, a valid local flow split exists iff every nonempty source subset $S \subseteq N(u)$ satisfies $\sum_{v \in S} y_{vu}^{q-1} \le \sum_{t \in N_{\mathrm{allowed}}(S)} \text{demand}(t)$. For $|S|=1$ ($S=\{v\}$), $N_{\mathrm{allowed}}(\{v\})$ omits only $v$, yielding $y_{vu}^{q-1} \le Y_u^q - y_{uv}^q$, i.e.~\eqref{eq:rad3}. For $|S| \ge 2$, every sink $t \in N(u) \cup \{-1\}$ is allowed by at least one source in $S$, so $N_{\mathrm{allowed}}(S) = N(u) \cup \{-1\}$ has total demand $Y_u^q = \sum_{w \in N(u)} y_{wu}^{q-1} \ge \sum_{v \in S} y_{vu}^{q-1}$, which holds automatically by~\eqref{eq:rad2}. Finally, because the load index $q$ strictly increases by $+1$ along every terminal transition $(w,q-1)\to(u,q)$, the state-expanded graph over pairs $(u,q)$ (with source arcs at $q=1$ and sink arcs into the root) is a directed acyclic graph; chaining the valid local transportation splits inductively from $q=1$ to $q=k$ therefore decomposes any feasible LP vector globally into a nonnegative (conic) combination of valid 2-cycle-free $q$-routes whose weights sum to the feeder count $F$.
\end{proof}

For \texttt{topology = branched}, aggregate flow conservation $\sum_q q Y_u^q - \sum_{w,q} q y_{wu}^q = 1$ alone has the \emph{exact same} LP relaxation as SCF (confirmed to $0.00$\,m in Table~\ref{tab:ablation}, L0 vs.\ L1); strengthening requires node-level load-partition inequalities:

\begin{theorem}[Branched Superadditive Node Cuts and Arc-Specific Dominance]\label{thm:branched}
For any branched solution and every terminal $u \in T_0$:
\begin{enumerate}
\item For any superadditive $g:\{0,\dots,k-1\}\to\mathbb{R}_{\ge 0}$ with $g(0)=0$ (we use $g_d(p)=\lfloor p/d \rfloor$ for $d \in \{1,\dots,k-1\}$),
\begin{equation}\label{eq:superadd}
\sum_{w \in N(u)} \sum_{p=1}^{k-1} g(p)\, y_{wu}^p \;\le\; \sum_{q=2}^{k} g(q-1)\, Y_u^q.
\end{equation}
\item For every neighbor $w \in N(u)$ and load threshold $q \in \{1,\dots,k-1\}$,
\begin{equation}\label{eq:arcdom}
\sum_{p=q}^{k-1} y_{wu}^p \;\le\; \sum_{r=q+1}^{k} \Bigl(\sum_{v \in N(u)\setminus\{w\}} y_{uv}^r + y_{u,-1}^r\Bigr).
\end{equation}
\end{enumerate}
\end{theorem}
\begin{proof}
(1) If $Y_u^q=1$ and active children carry loads $p_1,\dots,p_m \ge 1$, then $\sum_{i=1}^m p_i = q-1$ and superadditivity gives $\sum_i g(p_i) \le g(q-1)$.
(2) If arc $(w,u)$ carries load $p \ge q$, then $u$'s subtree contains $u$ plus $w$'s subtree (size $r \ge p+1 \ge q+1$), and acyclicity forbids $(u,w)$, forcing $u$'s unique outgoing arc to enter some $v \neq w$ (or $-1$) with load $r \ge q+1$.
\end{proof}

\subsection{Dynamic Root Separation: Connectivity, RCIs, and Extended Capacity Cuts}

\begin{theorem}[Chv\'atal--Gomory Extended Capacity Cuts~\cite{uchoa2008}]\label{thm:ext}
For any nonempty $S \subsetneq T_0$ and positive rational $\rho = a/b$ ($a,b \in \mathbb{Z}_{>0}$),
\begin{equation}\label{eq:extcut}
\sum_{a' \in \delta^+(S)} \sum_{q} \lceil \rho q \rceil\, y_{a'}^q \;-\; \sum_{a' \in \delta^-(S)} \sum_{q} \lfloor \rho q \rfloor\, y_{a'}^q \;\ge\; \lceil \rho |S| \rceil
\end{equation}
is valid for both radial and branched topologies. Setting $\rho = 1/k$ recovers the Rounded Capacity Inequality (RCI) $x(\delta^+(S)) \ge \lceil |S|/k \rceil$.
\end{theorem}
\begin{proof}
Summing flow conservation over $u \in S$ cancels internal arcs, giving $\sum_{a' \in \delta^+(S)} \sum_q q y_{a'}^q - \sum_{a' \in \delta^-(S)} \sum_q q y_{a'}^q = |S|$. Multiplying by $\rho > 0$ and rounding coefficients up on $\delta^+(S)$ and down on $\delta^-(S)$ cannot decrease the left-hand side (as $y \ge 0$), and integrality of $y$ allows rounding the right-hand side to $\lceil \rho|S|\rceil$. At $\rho=1/k$, every terminal-to-terminal arc has $q \le k-1$, so $\lfloor q/k \rfloor = 0$ and $\lceil q/k \rceil = 1$.
\end{proof}

At each branch root LP, our separation loop generates: (1) exact connectivity cuts via minimum $u$-to-root cuts; (2) heuristic RCIs via shrinking edges with $\bar{x}_e = x_{uv}+x_{vu}=1$ (exact-safe once subtour constraints hold inside contracted components; every candidate subset $S$ is always verified on the exact unshrunk $\delta^+(S)$), connected components, and greedy max-connectivity growth; and (3) extended capacity cuts~\eqref{eq:extcut} over coprime $a/b$ ($2 \le b \le k$).

\subsection{Solver-Free Exact Rational Dual Certification}

\begin{theorem}[Neumaier--Shcherbina Safe Rational Dual Bounds~\cite{neumaier2004,cheung2017}]\label{thm:ns}
For a leaf LP $\min \{ c^\top z : \underline{b} \le A z \le \overline{b},\; l \le z \le u \}$ with finite $l,u \in \mathbb{Q}^n$, let $y \in \mathbb{Q}^m$ satisfy $y_i > 0 \Rightarrow \underline{b}_i > -\infty$ and $y_i < 0 \Rightarrow \overline{b}_i < +\infty$. With $d = c - A^\top y \in \mathbb{Q}^n$,
\begin{equation}
\mathrm{LB}(y) \;:=\; \sum_{i: y_i > 0} y_i \underline{b}_i + \sum_{i: y_i < 0} y_i \overline{b}_i + \sum_{j=1}^n \min(d_j l_j, d_j u_j) \;\le\; c^\top z
\end{equation}
for every feasible $z$. Setting $c=0$ and verifying $\mathrm{LB}(y) > 0$ certifies leaf infeasibility via Farkas' lemma.
\end{theorem}

Our standalone stdlib-only verifier (\texttt{verify\_\allowbreak certificate.py}, zero solver/OptiWindNet/NumPy imports, explicit \texttt{ValueError} checks immune to \texttt{python3 -O}, strict row-index bounds $0 \le r < m$, strict schema/duplicate-key/non-finite JSON validation, derived feeder-domain check $F_{\min}=\lceil T/k\rceil$, and an enforced $\mathrm{UB}-\mathrm{LB} \le 10^{-4}$\,m dual-bound certification threshold—explicitly labeling positive-gap runs \texttt{CERTIFIED BOUND <=1e-4m} rather than claiming zero-gap exactness unless $\mathrm{UB}-\mathrm{LB} \le 0$) hashes the canonical MILP instance including \texttt{rid}, \texttt{name}, and all terminal coordinates \texttt{VertexC[:T]} (substation, border, and obstacle geometries enter via \texttt{d2roots}, \texttt{E\_T}, and \texttt{crossings}, and are independently reconstructed from raw SQLite tables and cross-checked bit-for-bit against the live Zenodo DB by \texttt{src/verify\_certs\_against\_db.py}), rebuilds every base row and cut witness (cliques, RCIs $S$, extended cuts $(S,a,b)$) in exact Python \texttt{Fraction} arithmetic, checks exhaustive feeder-count and binary-branch coverage, evaluates $\mathrm{LB}(y)$ at every leaf, and checks primal feasibility including general exact rational segment intersection (detecting proper crossings, interior touching, and collinear overlap) on all non-adjacent selected terminal edges. None of the 7 Tier-1 certified solutions (including \emph{Tr\'eport}, which has 6 bent contour edges in $A$) select any bent contour edge; across the 23 Tier-2 closures, three solutions select 1--2 bent contour edges (\emph{Belwind} $k=8$: 1; \emph{Race Bank.1\_OSS} $k=5$: 1; $k=6$: 2), and full physical contour geometry is independently verified with $0$ errors by \texttt{OptiWindNet}'s \texttt{validate\_routeset}.

\section{Computational Experiments and Results}

All computations ran on an Apple M4 Max node (\texttt{studio64}, 16 CPU cores, 64.0\,GB RAM via \texttt{sysctl}) using HiGHS 1.16.1~\cite{huangfu2018}; reported solve times are single cold-start runs and naturally exhibit modest multi-threaded scheduling variance, so wall-clock ratios should be interpreted as order-of-magnitude indicators. MIP solves used \textbf{4 CPU threads}, \texttt{mip\_rel\_gap=0.0}, \texttt{mip\_abs\_gap=1e-6}, and \textbf{100\% cold start}; standalone root LP ablations (Table~\ref{tab:ablation}) ran on 1 thread. A brute-force exactness unit test (\texttt{src/finish\_certs\_and\_tests.py}) across 12 random planar instances ($R \in \{1,2\}$, $k \in \{3,4,5\}$, radial and branched) confirmed that our formulation matches exact brute-force optima to $<10^{-7}$ on 12/12 instances (extending an initial 8-instance $R=1$, $k \in \{3,4\}$ check during solver development). In addition, a dedicated verification test (\texttt{src/test\_rci\_ext\_active\_cert.py}) verified three certification paths directly in exact \texttt{Fraction} arithmetic inside \texttt{verify\_\allowbreak certificate.py}: (i) rebuilding ordered RCI and extended-cut witnesses on \emph{Amrumbank West} $k=6$ with strictly positive dual multipliers ($y_i > 0$ on 4 active RCIs and 5 active extended cuts) lifts the exact lower bound from $69{,}802.36$\,m to $69{,}904.23$\,m ($+101.87$\,m); (ii) multi-round interleaved cut replay on \emph{East Anglia ONE} ID~42335 ($F=14$, 2 rounds, 7 active RCIs and 13 active extended cuts) matches the HiGHS LP bound ($121{,}671.67$\,m) to $4.18\times 10^{-8}$\,m; and (iii) on a minimal 1-variable, 1-row infeasible LP unit test, live HiGHS 1.16.1 3-tuple Farkas dual-ray extraction (\texttt{getDualRay()}) passes exact \texttt{verify\_tree\_node} infeasibility verification (\texttt{farkas\_leaves=1}).

\paragraph{Purposive Suite Selection (67 of 255 Non-Augmented Open Instances) and Development Pilot Disclosure.}
During early solver development, we first ran a 23-instance, 60\,s warmstarted pilot (retained as historical development log \texttt{step1\_pilot\_results.json}, recorded prior to removing warmstarts via \texttt{ws\_arcs = None} in the shipped cold-start \texttt{src/polyhedral\_solver.py}) to verify feasibility, diagnose a root-LP dual timeout check, and finalize the cold-start solver; pilot runtimes are kept strictly separate from the clean reproducible cold-start benchmark below. Every single one of those 23 pilot instances is included in our final \textbf{67-instance cold-start benchmark suite} (zero excluded pilot instances), spanning \textbf{24 built and planned farms} (60 unmodified-site instances, 7 \texttt{.1\_OSS} instances, 0 hypothetical instances; covering North Sea, Baltic Sea, Kattegat, English Channel, Irish Sea, and Bohai Sea): (i) all 10 same-row open Danish instances (\emph{Horns Rev 1}, \emph{R\o{}dsand 2}, \emph{Anholt}); (ii) all 31 open instances across 13 small/medium or single-open farms (\emph{Tr\'eport}, \emph{Inch Cape}, \emph{Northwind}, \emph{Laoting Bodhi Island}, \emph{Baltic 2}, \emph{Meerwind}, \emph{Race Bank.1\_OSS}, \emph{Dogger Bank A}, \emph{Moray East.1\_OSS}, \emph{Sofia}, \emph{East Anglia ONE}, \emph{Greater Gabbard Inner}, \emph{Hornsea One} $R=3$); and (iii) a 26-instance stress subset spanning hard medium farms (\emph{Belwind} including radial $k=10$, \emph{Amrumbank West} including branched $k=11$), larger radial farms (\emph{West of Duddon Sands}, \emph{Hornsea Two West}, \emph{Sheringham Shoal.1\_OSS}, \emph{Seagreen}, \emph{Rampion}), and multi-substation \emph{Borssele} ($R=2$). Phase~A ran 63 instances (120\,s--240\,s, uniform per-branch split; \emph{Belwind}/\emph{Amrumbank West} radial $k=6,7$ received 180\,s, though \emph{Amrumbank West} $k=6$ finished in $""" + f"{amr6_t0:.1f} + {amr6_t1:.1f} = {amr6_tot:.1f}" + r"""$\,s); Phase~B ran 6 near-closed Phase~A instances plus 4 newly added radial $k=6,7$ instances (180\,s--300\,s, 85\% budget on $F=F_{\min}$). Because this 67-instance suite is purposive rather than uniformly sampled across all 255 open instances, the $""" + f"{n_closed}/{n_total}" + r"""$ closure rate should not be extrapolated uniformly to excluded $T \ge 140$ large-$k$ branched farms.

\subsection{Controlled Same-Hardware Baseline and Polyhedral Ablation}

\begin{table}[t]
\centering
\caption{Layer-by-layer 1-thread root LP gaps (0 B\&B nodes) and controlled 4-thread HiGHS 1.16.1 comparison (cold start, 120\,s SCF limit) between our standalone HiGHS re-implementation of \texttt{OptiWindNet}'s SCF model (verified by \texttt{src/verify\_scf\_match.py} to match native \texttt{OptiWindNet}'s root LP to max difference $""" + scf_max_diff_tex + r"""$\,m on all 10/10) and our polyhedral model. All gap percentages are measured consistently as $(z^* - \mathrm{LB})/z^*$ relative to the closed optimum (or published incumbent for still-open \emph{Belwind} branched $k=9$); SCF-HiGHS's own primal--dual gap is shown in parentheses. Columns L0--L5 use the shipped cut separator, """ + (
            r"and the freshly regenerated \texttt{Ours-HiGHS} MIP column uses the same post-fix separator."
            if is_fresh_mip_run else
            r"whereas the archived \texttt{Ours-HiGHS} MIP column retains the archived pre-fix cold-start benchmark timings."
        ) + r"""}
\label{tab:ablation}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}l c r r r r r r r r r r@{}}
\toprule
Farm & Topo & $k$ & L0: SCF & L1: LI & L2: +F & L3: +Clq & L4: +2c/SA & L5: +RCI/Ext ($t$) & CPLEX 3--6\,h & SCF-HiGHS (own) & Ours-HiGHS \\
\midrule
""" + table2_body + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

Table~\ref{tab:ablation} and Figure~\ref{fig:ablation} isolate the exact formulation effect:
\begin{enumerate}
\item \textbf{Controlled Same-Hardware Benchmark:} Using our standalone HiGHS re-implementation of \texttt{OptiWindNet}'s SCF model---verified by \texttt{src/verify\_scf\_match.py} (\texttt{scf\_match\_log.json}) to match native \texttt{OptiWindNet}'s \texttt{make\_min\_\allowbreak length\_model} root LP to max difference $""" + scf_max_diff_tex + r"""$\,m ($<10^{-7}$\,m) on all 10/10 instances---4-thread HiGHS closes \textbf{""" + f"{n_scf_closed}/{len(ablation)}" + r"""} instances within 120\,s (dual gaps to optimum or best published incumbent $""" + f"{min(scf_ctrl_opt_gaps):.2f}\\%\\text{{--}}{max(scf_ctrl_opt_gaps):.2f}\\%" + r"""$ ($""" + f"{min(scf_closed_only_gaps):.2f}\\%" + r"""$--$""" + f"{max(scf_closed_only_gaps):.2f}\\%" + r"""$ on the """ + str(n_ctrl_closed) + r""" closed instances), own primal--dual gaps $""" + f"{min(scf_ctrl_own_gaps):.2f}\\%\\text{{--}}{max(scf_ctrl_own_gaps):.2f}\\%" + r"""$, $""" + f"{fmt_int_tex(min(scf_ctrl_nodes))}\\text{{--}}{fmt_int_tex(max(scf_ctrl_nodes))}" + r"""$ nodes). On the exact same machine and solver, our polyhedral formulation closes \textbf{""" + f"{n_ctrl_closed}/{len(ablation)}" + r"""} to $0.00\%$ in $""" + f"{min_abl_closed_t:.1f}" + r"""$\,s--$""" + f"{max_abl_closed_t:.1f}" + r"""$\,s and cuts \emph{Belwind} branched $k=9$'s dual gap to incumbent from $""" + bel9_scf_gap_s + r"""\%$ to $""" + bel9_our_gap_s + r"""\%$ ($+""" + bel9_dbnd_s + r"""$\,m higher dual bound).
\item \textbf{Exact Layer Contributions:} Our 1-thread L5 root LP ($""" + f"{min_l5_t:.2f}\\,\\text{{s}}\\text{{--}}{max_l5_t:.2f}\\,\\text{{s}}" + r"""$, 0 nodes) strictly beats the same-row CPLEX 22.1.1 3--6\,h dual bound on all 10/10 instances by $+""" + f"{min_abl_gain:.1f}\\,\\text{{m}}\\text{{--}}+" + fmt_num_tex(max_abl_gain, 1) + r"""$\,m (and on all 10/10 even against cross-topology branched CPLEX bounds, including \emph{Race Bank.1\_OSS} $k=6$ where L5 reaches $""" + fmt_num_tex(rb6_l5_val, 1) + r"""$\,m vs.\ branched CPLEX's $101{,}380.3$\,m). On branched instances, L0 and L1 are identical while Theorem~\ref{thm:branched} (L4) jumps the bound by $+3{,}461$\,m--$+4{,}451$\,m. On radial instances, L1 closes $""" + f"{min_rad_l1:.1f}\\%\\text{{--}}{max_rad_l1:.1f}\\%" + r"""$ of the SCF root gap, L2 adds feeder-load tightening and prunes secondary $F$ branches, L4 adds up to $+""" + f"{anh_l4_gain:.1f}" + r"""$\,m (\emph{Anholt} $k=6$), and L5 adds up to $+""" + f"{rb6_l5_gain:.1f}" + r"""$\,m (\emph{Race Bank.1\_OSS} $k=6$; $+""" + f"{amr_l5_gain:.1f}" + r"""$\,m on \emph{Amrumbank West} $k=6$). Conversely, L3 (Bron--Kerbosch crossing cliques) yields $0.0$\,m root-LP gain on all 10 instances because \texttt{OptiWindNet} already emits all diagonal pairs/triples in $A$; """ + (
    (f"in these freshly regenerated Phase~A+B MIP runs (separator version \\texttt{{{_fresh_mip_versions_tex}}}), "
     f"root cuts activated on ${summary['closed_with_cuts']}/{n_closed}$ closed instances, "
     f"ordered RCI/extended cuts activate on ${n_certs_with_cuts}/{len(certs)}$ Tier-1 certificates, "
     f"and 1-thread L5 root bounds strictly lift on ${n_abl_l5_lift}/{len(ablation)}$ ablation instances.")
    if is_fresh_mip_run else
    (f"in the archived Phase~A+B MIP runs (recorded prior to fixing a factor-of-2 scaling bug in heuristic contracted-graph weights inside \\texttt{{separate\\_cuts}}, which only missed valid cuts without affecting feasibility or optima), "
     f"root cuts activated on ${summary['closed_with_cuts']}/{n_closed}$ closed instances "
     f"(with \\emph{{Race Bank.1\\_OSS}} $k=6$ closing in ${by_rid[45840]['cumulative_runtime']:.1f}$\\,s from a zero-cut root bound of $101{{,}}246.0$\\,m), "
     f"whereas under the shipped fixed separator used for Table~\\ref{{tab:ablation}}\\,L5 and all {len(certs)} Tier-1 certificates, "
     f"ordered RCI/extended cuts activate on ${n_certs_with_cuts}/{len(certs)}$ Tier-1 certificates "
     f"and strictly lift 1-thread L5 root bounds on ${n_abl_l5_lift}/{len(ablation)}$ ablation instances.")
) + r"""
\end{enumerate}

\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{fig2_ablation.pdf}
\caption{1-thread root LP gap (0 B\&B nodes) across polyhedral layers compared to same-row CPLEX 22.1.1 (3--6\,h B\&B). All 10 flagship instances beat same-row CPLEX's multi-hour dual bound before branching begins.}
\label{fig:ablation}
\end{figure}

\subsection{""" + str(n_closed) + r""" Non-Augmented Open Instances Closed to 0.00\% and """ + str(len(certs)) + r""" Solver-Free Rational Certificates}

\begin{table}[t]
\centering
\caption{All """ + str(n_closed) + r""" previously open non-augmented offshore wind instances (""" + str(n_closed_unmod) + r""" unmodified-site, """ + str(n_closed_1oss) + r""" \texttt{.1\_OSS} variants) from \texttt{OptiWindNet RouteSets} v5 closed to $0.00\%$ gap from 100\% cold start (4-thread HiGHS). All """ + str(n_closed_rad) + r""" radial instances enforce the database constraint \texttt{max\_feeders = "min+1"} ($F \le F_{\min}+1$); all """ + str(n_closed_br) + r""" branched instances (IDs~105, 128) have unbounded $F_{\max}=\infty$. $\dagger$: Tier-1 solver-free exact rational certificate (Table~\ref{tab:certs}); remaining """ + str(n_tier2) + r""" are Tier-2 HiGHS closures with exact rational primal and root-dual checks. $\ddagger$: cross-topology branched CPLEX bound already $\le 0.50\%$ (""" + f"{n_cross_all}/{n_closed}" + r""" strictly $>0.5\%$ even cross-topology). $\ast$: rerun in Phase~B; ``Ours $t$'' and ``Ratio'' use \emph{cumulative} Phase~A+B time (cross-hardware vs.\ warmstarted CPLEX 22.1.1). $\Delta$Obj is pre-detour MILP objective change; $\Delta$Len is \texttt{PathFinder} post-detour crossing-free physical length change vs.\ CPLEX (\texttt{validate\_routeset}: $0$ errors on """ + f"{n_closed}/{n_closed}" + r""").}
\label{tab:closed30}
\scriptsize
\setlength{\tabcolsep}{2.9pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}r l c r c r r r r r r r r r@{}}
\toprule
ID & Offshore Wind Farm & Ctry & $T$ & Topo & $k$ & Pub. Obj & Pub. Gap & Pub. $t$ & Opt. Obj & $\Delta$Obj & $\Delta$Len & Ours $t$ & Ratio \\
\midrule
""" + table1_body + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{table}[t]
\centering
\caption{Tier-1 Certification: 7 flagship closures backed by standalone, solver-free exact rational Neumaier--Shcherbina B\&B proof certificates verified under \texttt{python3 -O src/verify\_certificate.py} (""" + str(tot_farkas_leaves) + r""" Farkas leaves; """ + str(n_certs_with_cuts) + "/" + str(len(certs)) + r""" certificates exercise ordered multi-round RCI/Ext cuts totaling """ + str(tot_cert_rci) + r""" RCIs and """ + str(tot_cert_ext) + r""" extended cuts; all SHA-256 hashes bind \texttt{rid}, \texttt{name}, and terminal coordinates \texttt{VertexC[:T]} and match the live Zenodo SQLite DB bit-for-bit via \texttt{src/verify\_certs\_against\_db.py}). Column $F_{\max}$ shows the exact database feeder limit enforced by each certificate (\texttt{min+1} on all """ + str(n_rad_certs) + r""" radial certificates, including \emph{Tr\'eport} ID~34351, and $\infty$ on all """ + str(n_br_certs) + r""" branched certificates).}
\label{tab:certs}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}r l c r c r r r r r l@{}}
\toprule
ID & Offshore Wind Farm & Topo & $k$ & $F_{\max}$ & Pub. Gap & Cert. UB (m) & $\Delta$Obj & Dual Leaves & $\mathrm{UB}-\mathrm{LB}$ & Instance SHA-256 \\
\midrule
""" + table3_body + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

Table~\ref{tab:closed30} lists all \textbf{""" + str(n_closed) + r""" closed instances} across """ + str(n_closed_farms) + r""" European farms (""" + str(n_closed_unmod) + r""" unmodified-site instances, """ + str(n_closed_1oss) + r""" \texttt{.1\_OSS} instances), including all \textbf{10 Danish instances} with published same-row gap $>0.5\%$ (8 strictly $>0.5\%$ even against cross-topology branched CPLEX bounds; \emph{Horns Rev 1} $5/5$, \emph{R\o{}dsand 2} $1/1$, \emph{Anholt} $4/4$). Using full cumulative Phase~A+B wall-clock time for the 3 rerun closures (\emph{Anholt} $k=9$: """ + _fmt_rerun(45758) + r"""; \emph{Baltic 2} $k=8$: """ + _fmt_rerun(35900) + r"""; \emph{Dogger Bank A} $k=9$: """ + _fmt_rerun(45793) + r"""), cross-hardware wall-clock ratios span $""" + f"{fmt_int_tex(summary['min_cum_ratio_closed'])}{{\\times}}\\text{{--}}{fmt_int_tex(summary['max_cum_ratio_closed'])}\\times" + r"""$ (median $""" + f"{summary['median_cum_ratio_closed']:.0f}\\times" + r"""$, geometric mean $""" + f"{summary['geomean_cum_ratio_closed']:.0f}\\times" + r"""$; Figure~\ref{fig:speedup}). Table~\ref{tab:certs} reports the \textbf{7 Tier-1 solver-free exact rational dual-bound certificates}, certifying $\mathrm{UB}-\mathrm{LB} \le """ + fmt_sci_tex(max_cert_gap) + r"""$\,m ($""" + fmt_sci_tex(min_cert_gap) + r"""$\,m--$""" + fmt_sci_tex(max_cert_gap) + r"""$\,m) in """ + f"{min_cert_leaves}--{max_cert_leaves}" + r""" dual leaves (""" + str(n_certs_with_cuts) + "/" + str(len(certs)) + r""" exercising ordered multi-round RCI/Ext cut witnesses), and Figure~\ref{fig:layouts} visualizes four newly closed North Sea topologies that strictly improve CPLEX 22.1.1's pre-detour MILP objective.

\begin{figure}[t]
\centering
\includegraphics[width=0.96\linewidth]{fig1_layouts.pdf}
\caption{Four newly closed North Sea topologies (three unmodified farms and the single-substation variant \emph{Race Bank.1\_OSS}) achieving strictly shorter pre-detour MILP objectives than CPLEX 22.1.1's 5.7\,h runs. Solid segments show crossing-free terminal-to-terminal cables in $A$ (drawn straight between endpoints, including two obstacle-detoured contour cables in panel~(b) and one in panel~(c)); dashed segments show straight pre-detour segmented feeders to the OSS (red square), routed around crossings by \texttt{PathFinder} to obtain the physical cable lengths in Tables~\ref{tab:closed30} and~\ref{tab:detours}.}
\label{fig:layouts}
\end{figure}

\subsection{Post-Detour Crossing-Free Physical Lengths and Full-Database Audit}

\begin{table}[t]
\centering
\caption{Pre-detour MILP objective vs.\ \texttt{OptiWindNet} \texttt{PathFinder} post-detour crossing-free physical length (\texttt{validate\_routeset}: $0$ errors on all """ + str(n_imp_detours) + r""") for every instance improving CPLEX 22.1.1's objective, checked against ALL rows in \texttt{RouteSets} v5 (including \texttt{baselines.hgs}, \texttt{baselines.lkh}, and cross-topology runs). All """ + str(n_closed) + r""" closed post-detour $\Delta$Len values appear in Table~\ref{tab:closed30}.}
\label{tab:detours}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}r l c r c r r r r r r r c@{}}
\toprule
ID & Offshore Wind Farm & Topo & $k$ & Status & Pub. Obj & Ours Obj & $\Delta$Obj & Pub. Len & Ours Len & $\Delta$Len & $D$ & $<$DB (Same / Any) \\
\midrule
""" + table5_body + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

All \textbf{""" + f"{n_total_detours}/{n_total_detours}" + r"""} closed or improved-objective solutions were routed through \texttt{OptiWindNet}'s exact \texttt{G\_from\_S} + \texttt{PathFinder} pipeline and passed \texttt{validate\_routeset} with \textbf{0 errors} (zero physical crossings across all terminal cables and detoured feeders). Combining Tables~\ref{tab:closed30} and~\ref{tab:detours}:
\begin{itemize}
\item \textbf{""" + str(n_shorter_same) + r""" strictly shorter crossing-free physical networks beating every same-topology DB entry (CPLEX, HGS, LKH):} """ + n_shorter_new_word + r""" newly discovered topologies---""" + shorter_new_list_tex + r"""---plus \emph{Horns Rev 1} branched $k=6$ (ID~128, $-239.46$\,m shorter than branched CPLEX, matching published radial ID~44414 at $71{,}048.17$\,m). """ + n_shorter_any_word + r""" of these---\textbf{""" + shorter_any_list_tex + r"""}---beat \textbf{every row in the entire \texttt{RouteSets} v5 database across all solvers and both topologies}.
\item \textbf{Cross-topology equivalence and case-by-case post-detour increases:} For \emph{Horns Rev 1} $k=6$ (ID~128, branched) and $k=5$ (ID~45865, radial), our Tier-1 certified objectives ($70{,}990.84$\,m and $79{,}722.82$\,m) improve their same-topology CPLEX incumbents by $21.77$\,m and $17.13$\,m while matching the published opposite-topology incumbents (ID~44414 radial and ID~105 branched). Across all """ + str(n_closed) + r""" closed instances (Table~\ref{tab:closed30}), \textbf{4 closed solutions yield longer post-detour physical cable lengths} than CPLEX's stored solution, for three distinct reasons:
  \begin{enumerate}
  \item \emph{Recorded CPLEX solution-pool screening} (ID~32580, $+341.51$\,m; ID~45866, $+80.92$\,m): \texttt{misc['pool\_entry']} records non-incumbent pool entries (\texttt{[2, 41728.89]} and \texttt{[1, 112287.43]}) whose pre-detour costs exceed the optimum by $52.94$\,m and $2.43$\,m but yield shorter post-detour lengths.
  \item \emph{Suboptimal CPLEX incumbent with fewer detours} (ID~45865, $+29.79$\,m): CPLEX's best incumbent (\texttt{pool\_entry=[0, 79739.95]}) missed the pre-detour optimum by $17.13$\,m yet incurred $46.92$\,m less downstream \texttt{PathFinder} detour overhead ($D=18$ vs.\ $D=20$ detour vertices across 11 detoured feeder paths in both layouts, yielding $+29.79$\,m net).
  \item \emph{Unannotated legacy build layout} (ID~105, $+448.86$\,m): generated under an older build (\texttt{interarray-0.0.1-89}) without pool metadata, storing a layout whose pre-detour cost exceeds \texttt{routeset.objective} by $138.95$\,m while detouring more cheaply.
  \end{enumerate}
  Additionally, closed ID~33251 (\emph{Meerwind} $k=7$) ties CPLEX's post-detour length ($\Delta\text{Len}=0.0$\,m) but is $52.17$\,m longer than the shortest same-topology heuristic entry in \texttt{RouteSets} v5. Collectively, these cases illustrate that minimizing pre-detour MILP cost without downstream detour screening does not guarantee minimum post-detour length~\cite{alencar2026ejor}. Separately, on five closed radial instances (IDs~35182, 35263, 35056, 35900, 36658), \texttt{RouteSets} v5 records a same-topology \texttt{baselines.hgs} row whose stored \texttt{routeset.objective} (logged in \texttt{detour\_and\_db\_check.json}) lies $1.3$--$12.2$\,m below our closed MILP objective over $A$; this reflects a discrepancy between the historical HGS run's stored \texttt{routeset.objective} and exact edge-length evaluation over $A$ whose internal historical cause is unresolved from the current repository checkout (for instance, on ID~35900 with $D=0$, historical HGS row~21015 shares the identical zero-detour layout and physical \texttt{routeset.length} of $59{,}411.24$\,m while storing \texttt{routeset.objective} $= 59{,}409.73$\,m). Re-evaluated in $A$, every HGS layout across all 30 closed instances costs at least our closed objective, and on these five instances none beats our \texttt{PathFinder} physical length (while on three of the four post-detour-increase cases listed above---IDs~32580, 45865, and 45866---a same-topology HGS row also achieves a shorter post-detour length).
\end{itemize}

\subsection{Gap Reductions and Honest Scaling Limitations}

\begin{table}[t]
\centering
\caption{""" + str(n_top_red) + r""" unclosed instances achieving $>50\%$ combined gap reduction over CPLEX 22.1.1's 5.7--6.0\,h runs. ``Comb.\ Gap'' pairs our HiGHS MIP dual bound (which is at least our Neumaier--Shcherbina safe root dual bound) with $\min(\text{Pub.\ Obj}, \text{Ours Obj})$; ``Ours $t$'' is cumulative Phase~A+B runtime.}
\label{tab:gapred}
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}r l r c r r r r r r r r@{}}
\toprule
ID & Offshore Wind Farm & $T$ & Topo & $k$ & Pub. Gap & Cold Gap & Comb. Gap & Red. & $\Delta$Bnd (m) & $\Delta$Obj (m) & Ours $t$ \\
\midrule
""" + table4_body + r"""
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{fig3_gap_speedup.pdf}
\caption{(a) Published CPLEX 22.1.1 same-row open gap vs.\ our cumulative cold-start closure time for all """ + str(n_closed) + r""" closed instances; (b) top 12 cross-hardware wall-clock ratios ($""" + f"{fmt_int_tex(top12_min)}{{\\times}}\\text{{--}}{fmt_int_tex(top12_max)}\\times" + r"""$).}
\label{fig:speedup}
\end{figure}

Across all \textbf{""" + str(n_total) + r"""} tested instances, we beat the best published exact dual bound (3--6\,h CPLEX or 1\,h Gurobi) on \textbf{""" + str(n_beat_dual) + r"""/""" + str(n_total) + r"""} instances, cutting combined gaps by $""" + rf"{min_top_red:.1f}\%" + r"""$--$""" + rf"{max_top_red:.1f}\%" + r"""$ on """ + str(n_top_red) + r""" unclosed instances (Table~\ref{tab:gapred}, including \emph{Hornsea Two West} $k=6$: """ + _fmt_gap_ex(45848) + r""", and \emph{Belwind} radial $k=10$: """ + _fmt_gap_ex(40467) + r""").

\paragraph{Honest Limitations (Primal and Dual Failure Audit).}
Across all """ + str(n_total) + r""" cold-start runs, our primal objective is strictly better than warmstarted CPLEX/Gurobi on \textbf{""" + str(n_primal_better) + r"""/""" + str(n_total) + r"""}, equal on \textbf{""" + str(n_primal_equal) + r"""/""" + str(n_total) + r"""}, and """ + ("worse (including " + str(n_no_primal) + " without incumbent)" if n_no_primal > 0 else "worse") + r""" on \textbf{""" + str(n_primal_worse) + r"""/""" + str(n_total) + r"""} instances. Our dual bound remains below the best published exact bound on \textbf{""" + str(n_fail_dual) + r"""/""" + str(n_total) + r"""} instances:
\begin{itemize}
\item \textbf{""" + str(n_fail_br) + r""" branched instances:} """ + fail_br_tex + r""". Within the 120\,s cold-start budget, """ + str(n_sev_br) + r""" of these runs failed severely, ending with $""" + sev_min_s + r"""\%$--$""" + sev_max_s + r"""\%$ gaps (\emph{Dogger Bank A} $k=11$: $""" + f"{by_rid[3067]['our_gap_pct']:.1f}\\%" + r"""$; \emph{Hornsea One} $R=3$: $""" + f"{by_rid[95]['our_gap_pct']:.1f}\\%" + r"""$; and all three \emph{Borssele} $R=2$ runs: $""" + f"{min(_bors_gaps):.1f}\\%" + r"""$--$""" + f"{max(_bors_gaps):.1f}\\%" + r"""$, where the root LP timed out at 30\,s leaving a safe root dual bound of $0$). Thus, for branched networks with $k \ge 7$ and $T \ge 80$, dense node/dominance rows and load symmetry degrade cold-start convergence on most instances ($""" + br_ge7_ratio_s + r"""$ failing to beat the best published bound, though """ + br_ge7_beat_tex + r""" still improve CPLEX's bound).
\item \textbf{""" + str(n_fail_rad) + r""" high-capacity radial instances ($k \ge 9$):} """ + fail_rad_tex + r""", where large static $O(k|E_T|)$ layered LPs slow branch-and-bound node throughput so the 60\,s per-branch cold-start MIP budget expires before surpassing 5.7\,h CPLEX bounds.
\end{itemize}
Closing $T \ge 100$ large-$k$ and large branched instances cleanly calls for Branch-Cut-and-Price~\cite{uchoa2008} with $ng$-route/tree pricing~\cite{baldacci2011} and limited-memory rank-1 cuts~\cite{pecin2017}.

\section{Conclusion, Artifact Provenance, and AI Assistance Disclosure}

Strengthening \texttt{OptiWindNet}'s single-commodity flow formulation with load-indexed disaggregation, feeder-count disjunction, exact radial 2-cycle elimination, branched superadditive and arc-dominance cuts, and root capacity separation closes \textbf{""" + str(n_closed) + r""" previously open non-augmented offshore wind instances} (""" + str(n_closed_unmod) + r""" unmodified-site, """ + str(n_closed_1oss) + r""" \texttt{.1\_OSS} variants across """ + str(n_closed_farms) + r""" European farms; """ + f"{n_cross_all}/{n_closed}" + r""" strictly $>0.5\%$ even against cross-topology branched bounds; all """ + str(n_dk_closed) + r""" same-row open Danish instances) to $0.00\%$ gap under each instance's exact database feeder limit using 4-thread open-source HiGHS from cold start, outperforms a verified SCF re-implementation decisively under controlled same-hardware conditions ($""" + f"{n_ctrl_closed}/{len(ablation)}" + r"""$ vs.\ $""" + f"{n_scf_closed}/{len(ablation)}" + r"""$ closed), delivers \textbf{""" + str(len(certs)) + r""" solver-free exact rational Neumaier--Shcherbina certificates} verified under \texttt{python3 -O} to $\mathrm{UB}-\mathrm{LB} \le """ + fmt_sci_tex(max_cert_gap) + r"""$\,m, and yields \textbf{""" + str(n_shorter_same) + r""" strictly shorter \texttt{PathFinder}-validated crossing-free physical cable networks} than every same-topology entry in \texttt{RouteSets} v5 (""" + str(n_shorter_new) + r""" newly discovered topologies, plus \emph{Horns Rev 1} ID~128 matching radial ID~44414).

\paragraph{Artifact Provenance.}
All input benchmark instances originate from DTU Wind Energy's public Zenodo dataset \texttt{OptiWindNet RouteSets} release \texttt{26.12-v5}~\cite{alencar2026zenodo} (CC-BY-4.0; uncompressed SQLite file \texttt{optiwindnet-\allowbreak routesets-\allowbreak r26.12-v5.sqlite} MD5 \texttt{780e1dc9\allowbreak df1d57b6\allowbreak 641d5d04\allowbreak afe2f4ed}), evaluated against \texttt{DTUWindEnergy/\allowbreak OptiWindNet} commit \texttt{664de870}. Our solver (\texttt{src/\allowbreak polyhedral\_solver.py}), standalone stdlib rational verifier (\texttt{src/\allowbreak verify\_certificate.py}), active-cut test (\texttt{src/\allowbreak test\_rci\_ext\_\allowbreak active\_cert.py}), DB-binding verifier (\texttt{src/\allowbreak verify\_certs\_against\_db.py}), feeder-pruning audit (\texttt{src/\allowbreak check\_fmin2\_pruning.py}, \texttt{fmin2\_pruning\_check.json}), SCF-equivalence verifier and log (\texttt{src/\allowbreak verify\_scf\_match.py}, \texttt{scf\_match\_log.json}), strict RFC~8259 JSON logs, \texttt{README.md}, pinned \texttt{requirements.txt}, and 7 proof certificates reside in a pre-release local archival package accompanying this manuscript (public repository/DOI deposit pending upon peer-reviewed release; they are not hosted on DTU's Zenodo record).

\paragraph{AI Assistance Disclosure.}
This study was directed by Anders Houlberg (Research Lead, Ainders), who bears full scientific responsibility for all claims and artifacts. Within the Ainders Anton/Joan research workflow (where ``Joan'' and ``Anton'' denote the AI research assistant personas credited alongside Gemini in the byline, rather than additional human co-authors), AI coding and reasoning systems---Google Gemini~4 (Neon), Anthropic Claude Opus~5.6, and OpenAI GPT-6.3-Astra---assisted with polyhedral formulation analysis, solver/verifier software engineering (Python, HiGHS 1.16.1, \texttt{OptiWindNet}, Tectonic 0.17.0), manuscript drafting, and independent adversarial code/proof auditing. Every reported numerical result, database cross-check, \texttt{PathFinder} validation, and exact rational proof certificate was independently executed and verified computationally on local Apple Silicon hardware.

\begin{thebibliography}{14}
\bibitem{alencar2026ejor}
M.~Souza de Alencar, T.~G\"o\c{c}men, and N.~A.~Cutululis.
\newblock Flexible cable routing framework for wind farm collection system optimization.
\newblock \emph{European Journal of Operational Research}, 329(3):1037--1051, 2026.
\newblock doi:10.1016/j.ejor.2025.07.069.

\bibitem{alencar2026wes}
M.~Souza de Alencar, T.~G\"o\c{c}men, and N.~A.~Cutululis.
\newblock OptiWindNet RouteSets: a solver-diverse benchmark dataset for the offshore wind-farm cable routing problem.
\newblock \emph{Wind Energy Science Discussions}, preprint, 2026.
\newblock doi:10.5194/wes-2026-124.

\bibitem{alencar2026zenodo}
M.~Souza de Alencar.
\newblock OptiWindNet RouteSets (26.12-v5) [Data set].
\newblock Zenodo, December 2026. doi:10.5281/zenodo.25504573.

\bibitem{bauer2015}
J.~Bauer and J.~Lysgaard.
\newblock The offshore wind farm array cable layout problem: a planar open vehicle routing problem.
\newblock \emph{Journal of the Operational Research Society}, 66(3):360--368, 2015.

\bibitem{pillai2015}
A.~C.~Pillai, J.~Chick, L.~Johanning, M.~Khorasanchi, and V.~de~Laleu.
\newblock Offshore wind farm electrical cable layout optimization.
\newblock \emph{Engineering Optimization}, 47(12):1689--1708, 2015.

\bibitem{fischetti2018}
M.~Fischetti and D.~Pisinger.
\newblock Optimizing wind farm cable routing considering power losses.
\newblock \emph{European Journal of Operational Research}, 270(3):917--930, 2018.

\bibitem{cazzaro2022}
D.~Cazzaro and D.~Pisinger.
\newblock Balanced cable routing for offshore wind farms with obstacles.
\newblock \emph{Networks}, 80(4):386--406, 2022.

\bibitem{christofides1981}
N.~Christofides, A.~Mingozzi, and P.~Toth.
\newblock Exact algorithms for the vehicle routing problem, based on spanning tree and shortest path relaxations.
\newblock \emph{Mathematical Programming}, 20(1):255--282, 1981.

\bibitem{gouveia1995}
L.~Gouveia.
\newblock A $2n$-constraint formulation for the capacitated minimal spanning tree problem.
\newblock \emph{Operations Research}, 43(1):130--141, 1995.

\bibitem{gouveia1998}
L.~Gouveia.
\newblock Using variable redefinition for computing lower bounds for minimum spanning and Steiner trees with hop constraints.
\newblock \emph{INFORMS Journal on Computing}, 10(2):180--188, 1998.

\bibitem{uchoa2008}
E.~Uchoa, R.~Fukasawa, J.~Lysgaard, A.~Pessoa, M.~Poggi de Arag\~ao, and D.~Andrade.
\newblock Robust branch-cut-and-price for the capacitated minimum spanning tree problem over a large extended formulation.
\newblock \emph{Mathematical Programming}, 112(2):443--472, 2008.

\bibitem{baldacci2011}
R.~Baldacci, A.~Mingozzi, and R.~Roberti.
\newblock New route relaxation and pricing strategies for the vehicle routing problem.
\newblock \emph{Operations Research}, 59(5):1269--1283, 2011.

\bibitem{pecin2017}
D.~Pecin, A.~Pessoa, M.~Poggi, and E.~Uchoa.
\newblock Improved branch-cut-and-price for capacitated vehicle routing.
\newblock \emph{Mathematical Programming Computation}, 9(1):61--100, 2017.

\bibitem{huangfu2018}
Q.~Huangfu and J.~A.~J.~Hall.
\newblock Parallelizing the dual revised simplex method.
\newblock \emph{Mathematical Programming Computation}, 10(1):119--142, 2018.

\bibitem{neumaier2004}
A.~Neumaier and O.~Shcherbina.
\newblock Safe bounds in linear and mixed-integer linear programming.
\newblock \emph{Mathematical Programming}, 99(2):283--296, 2004.

\bibitem{cheung2017}
K.~K.~H.~Cheung, A.~M.~Gleixner, and D.~E.~Steffy.
\newblock Verifying integer programming results.
\newblock In \emph{Integer Programming and Combinatorial Optimization (IPCO 2017)}, LNCS 10328, pp.~148--160. Springer, 2017.
\end{thebibliography}

\end{document}
"""

with open("paper/dk9_optiwindnet.tex", "w") as f:
    f.write(tex)
print(f"RC1 paper + all 3 figures generated! Total={n_total}, beat_dual={n_beat_dual}, top_red={n_top_red}, primal={n_primal_better}/{n_primal_equal}/{n_primal_worse}")
