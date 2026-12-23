"""Verify RCI & Extended Capacity Cut witness reconstruction in verify_certificate.py
with STRICTLY POSITIVE dual multipliers (y_i > 0) contributing directly to LB."""
import json
import os
import sys
import highspy
import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import (
    export_instance_from_db, build_crossing_cliques, _build_branch_model,
    _load_into_highs, separate_cuts, _build_rci_row, _build_ext_row
)
from verify_certificate import rebuild_branch_lp, safe_dual_bound

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
# Use Amrumbank West k=6 (id=35263) where L5 RCI+Ext cuts lift root LP by +101.87m!
inst = export_instance_from_db(DB, 35263)
clq = build_crossing_cliques(inst)
mod = _build_branch_model(inst, inst["min_f"], inst["min_f"], clq, lp_only=True)
h_lp = _load_into_highs(mod, [], lp_only=True, time_limit=30.0, threads=1)
h_lp.run()
if h_lp.modelStatusToString(h_lp.getModelStatus()) != "Optimal":
    raise RuntimeError(f"Expected Optimal initial LP, got {h_lp.modelStatusToString(h_lp.getModelStatus())!r}")
lb_before = float(h_lp.getInfo().objective_function_value)

seen_rci, seen_ext = set(), set()
rci_w, ext_w, cut_w = [], [], []
INF = highspy.kHighsInf
for rnd in range(8):
    cv = np.array(h_lp.getSolution().col_value)
    rcis, exts = separate_cuts(inst, mod, cv, seen_rci, seen_ext)
    if not rcis and not exts:
        break
    add_rlb, add_rub, add_starts, add_inds, add_vals = [], [], [], [], []
    for _, S_set, rhs in rcis:
        seen_rci.add(S_set)
        row = _build_rci_row(mod, S_set, rhs)
        s_o = sorted(S_set); rci_w.append(s_o); cut_w.append(["rci", s_o])
        add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
        add_rlb.append(row[2]); add_rub.append(INF)
    for _, S_set, a, b, rhs in exts:
        seen_ext.add((S_set, a, b))
        row = _build_ext_row(inst, mod, S_set, a, b, rhs)
        s_o = sorted(S_set); ext_w.append([s_o, int(a), int(b)]); cut_w.append(["ext", s_o, int(a), int(b)])
        add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
        add_rlb.append(row[2]); add_rub.append(INF)
    h_lp.addRows(len(add_rlb), np.array(add_rlb), np.array(add_rub), len(add_inds),
                 np.array(add_starts, dtype=np.int32), np.array(add_inds, dtype=np.int32), np.array(add_vals))
    h_lp.run()
    if h_lp.modelStatusToString(h_lp.getModelStatus()) != "Optimal":
        raise RuntimeError(f"Expected Optimal cut-round LP, got {h_lp.modelStatusToString(h_lp.getModelStatus())!r}")

y_dual = h_lp.getSolution().row_dual
n_base = len(mod["rows"])
active_rci = sum(1 for k_i, cw in enumerate(cut_w) if cw[0] == "rci" and y_dual[n_base + k_i] > 1e-6)
active_ext = sum(1 for k_i, cw in enumerate(cut_w) if cw[0] == "ext" and y_dual[n_base + k_i] > 1e-6)
if active_rci < 1 or active_ext < 1:
    raise RuntimeError("Expected strictly positive dual multipliers on RCI/Ext cuts!")

# Rebuild independently inside zero-trust verify_certificate.py and compute exact Fraction LB!
costs, lbs, ubs, rows = rebuild_branch_lp(inst, inst["min_f"], inst["min_f"], clq, rci_w, ext_w, cut_witnesses=cut_w)
y_sparse = [[i, float(v)] for i, v in enumerate(y_dual) if abs(v) > 1e-13]
exact_lb = float(safe_dual_bound(costs, lbs, ubs, rows, y_sparse))
if exact_lb <= lb_before + 50.0:
    raise RuntimeError(f"Expected exact LB > {lb_before+50}, got {exact_lb}")
print(f"[PASS ACTIVE CUT WITNESS] Amrumbank West k=6: LB lifted {lb_before:.2f} -> {exact_lb:.2f} (+{exact_lb-lb_before:.2f}m) with active_rci={active_rci}, active_ext={active_ext} strictly positive dual multipliers in pure Fraction arithmetic!")

# M3 Regression: Multi-round interleaved RCI + Extended Capacity Cuts on East Anglia ONE (id=42335, F=14)
inst_ea = export_instance_from_db(DB, 42335)
clq_ea = build_crossing_cliques(inst_ea)
mod_ea = _build_branch_model(inst_ea, 14, 14, clq_ea, lp_only=True)
h_ea = _load_into_highs(mod_ea, [], lp_only=True, time_limit=30.0, threads=1)
h_ea.run()
if h_ea.modelStatusToString(h_ea.getModelStatus()) != "Optimal":
    raise RuntimeError("Expected Optimal initial LP on East Anglia ONE id=42335")
seen_r2, seen_e2 = set(), set()
cut_w_ord = []
for _rnd in range(2):
    cv2 = np.array(h_ea.getSolution().col_value)
    rc2, ex2 = separate_cuts(inst_ea, mod_ea, cv2, seen_r2, seen_e2)
    add_rlb, add_rub, add_starts, add_inds, add_vals = [], [], [], [], []
    for _, S_set, rhs in rc2:
        seen_r2.add(S_set)
        row = _build_rci_row(mod_ea, S_set, rhs)
        cut_w_ord.append(["rci", sorted(S_set)])
        add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
        add_rlb.append(row[2]); add_rub.append(INF)
    for _, S_set, a, b, rhs in ex2:
        seen_e2.add((S_set, a, b))
        row = _build_ext_row(inst_ea, mod_ea, S_set, a, b, rhs)
        cut_w_ord.append(["ext", sorted(S_set), int(a), int(b)])
        add_starts.append(len(add_inds)); add_inds.extend(row[0]); add_vals.extend(row[1])
        add_rlb.append(row[2]); add_rub.append(INF)
    h_ea.addRows(len(add_rlb), np.array(add_rlb), np.array(add_rub), len(add_inds),
                 np.array(add_starts, dtype=np.int32), np.array(add_inds, dtype=np.int32), np.array(add_vals))
    h_ea.run()
    if h_ea.modelStatusToString(h_ea.getModelStatus()) != "Optimal":
        raise RuntimeError("Expected Optimal cut-round LP on East Anglia ONE id=42335")
lp_ea = float(h_ea.getInfo().objective_function_value)
y_ea = h_ea.getSolution().row_dual
n_base_ea = len(mod_ea["rows"])
pos_rci_ea = sum(1 for k_i, cw in enumerate(cut_w_ord) if cw[0] == "rci" and y_ea[n_base_ea + k_i] > 1e-6)
pos_ext_ea = sum(1 for k_i, cw in enumerate(cut_w_ord) if cw[0] == "ext" and y_ea[n_base_ea + k_i] > 1e-6)
if pos_rci_ea == 0 or pos_ext_ea == 0:
    raise RuntimeError(f"Expected positive duals on both families, got rci={pos_rci_ea}, ext={pos_ext_ea}")
costs_ea, lbs_ea, ubs_ea, rows_ea = rebuild_branch_lp(inst_ea, 14, 14, clq_ea, [], [], cut_witnesses=cut_w_ord)
y_sp_ea = [[i, float(v)] for i, v in enumerate(y_ea) if abs(v) > 1e-13]
exact_ea = float(safe_dual_bound(costs_ea, lbs_ea, ubs_ea, rows_ea, y_sp_ea))
if abs(exact_ea - lp_ea) > 1e-4:
    raise RuntimeError(f"M3 multi-round ordered replay mismatch: exact={exact_ea} vs lp={lp_ea}")
print(f"[PASS M3 MULTI-ROUND CUTS] East Anglia ONE id=42335 (2 interleaved rounds, pos_rci={pos_rci_ea}, pos_ext={pos_ext_ea}): exact replay={exact_ea:.4f} vs LP={lp_ea:.4f} (diff={abs(exact_ea-lp_ea):.2e} m)!")

# M4 Regression: Live HiGHS 1.16.1 Farkas ray extraction + verify_certificate.py verification!
from certify import _extract_farkas_ray
from verify_certificate import verify_tree_node
h_inf = highspy.Highs()
h_inf.silent()
h_inf.addCols(1, np.array([0.0]), np.array([0.0]), np.array([1.0]), 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
h_inf.addRows(1, np.array([2.0]), np.array([INF]), 1, np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), np.array([1.0]))
h_inf.run()
if h_inf.modelStatusToString(h_inf.getModelStatus()) != "Infeasible":
    raise RuntimeError("Expected Infeasible LP in M4 test")
ray = _extract_farkas_ray(h_inf, 1)
if ray is None:
    raise RuntimeError("M4 failed to extract Farkas ray from HiGHS 1.16.1!")
from fractions import Fraction
f_rows = [([0], [1], 2, None)]
f_ok = False
for sign in (1.0, -1.0):
    ysp = [[0, sign * float(ray[0])]]
    try:
        leaves_s = {"dual": 0, "farkas": 0}
        verify_tree_node({"type": "leaf", "infeasible": True, "y_dual_sparse": ysp}, [Fraction(0)], [Fraction(0)], [Fraction(1)], f_rows, leaves_s)
        if leaves_s["farkas"] == 1:
            f_ok = True
            break
    except ValueError:
        pass
if not f_ok:
    raise RuntimeError("M4 extracted Farkas ray failed verify_tree_node verification!")
print("[PASS M4 FARKAS RAY] Live HiGHS 1.16.1 3-tuple getDualRay() extracted & verified by verify_certificate.py (farkas_leaves=1)!")
