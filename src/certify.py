"""Generate 100% Solver-Free Exact Rational Branch-and-Bound Proof Certificates."""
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

import os
import sys
import time

import highspy
import numpy as np

sys.path.insert(0, "src")
from polyhedral_solver import (
    export_instance_from_db,
    build_crossing_cliques,
    _build_branch_model,
    _load_into_highs,
    separate_cuts,
    _build_rci_row,
    _build_ext_row,
)
from verifier import verify_safe_dual_lp, fraction_to_float_down
from verify_certificate import verify_certificate_file


def _sparse_dual(y_dual, tol=1e-13):
    return [[i, float(v)] for i, v in enumerate(y_dual) if abs(v) > tol]


def _extract_farkas_ray(h_lp, n_rows):
    """Extract Farkas dual ray for an infeasible LP using HiGHS getDualRay() (supports 2- and 3-tuple highspy returns)."""
    res = h_lp.getDualRay()
    if len(res) == 3:
        _, has_ray, ray = res
    else:
        has_ray, ray = res
    if has_ray:
        return ray
    return None


def certify_branch_tree(inst, F_lb, F_ub, cliques, ub_target, eps=1e-4, max_nodes=300, max_cut_rounds=10):
    """Build an explicit binary B&B tree whose every leaf has an exact Neumaier-Shcherbina dual >= ub_target - eps
    (or Farkas infeasibility proof)."""
    mod = _build_branch_model(inst, F_lb, F_ub, cliques, lp_only=True)
    h_lp = _load_into_highs(mod, [], lp_only=True, time_limit=180.0, threads=1)
    h_lp.run()

    extra_rows = []
    rci_witnesses = []
    ext_witnesses = []
    cut_witnesses = []
    seen_rci = set()
    seen_ext = set()
    INF = highspy.kHighsInf

    st0 = h_lp.modelStatusToString(h_lp.getModelStatus())
    if st0 == "Optimal":
        prev_lp = h_lp.getInfo().objective_function_value
        for rnd in range(max_cut_rounds):
            if prev_lp >= ub_target - eps * 0.5:
                break
            col_val = np.array(h_lp.getSolution().col_value)
            rcis, exts = separate_cuts(inst, mod, col_val, seen_rci, seen_ext)
            if not rcis and not exts:
                break
            add_rlb, add_rub, add_starts, add_inds, add_vals = [], [], [], [], []
            for viol, S_set, rhs in rcis:
                seen_rci.add(S_set)
                row = _build_rci_row(mod, S_set, rhs)
                extra_rows.append(row)
                s_ord = sorted(S_set)
                rci_witnesses.append(s_ord)
                cut_witnesses.append(["rci", s_ord])
                add_starts.append(len(add_inds))
                add_inds.extend(row[0]); add_vals.extend(row[1])
                add_rlb.append(row[2]); add_rub.append(INF)
            for viol, S_set, a, b, rhs in exts:
                seen_ext.add((S_set, a, b))
                row = _build_ext_row(inst, mod, S_set, a, b, rhs)
                extra_rows.append(row)
                s_ord = sorted(S_set)
                ext_witnesses.append([s_ord, int(a), int(b)])
                cut_witnesses.append(["ext", s_ord, int(a), int(b)])
                add_starts.append(len(add_inds))
                add_inds.extend(row[0]); add_vals.extend(row[1])
                add_rlb.append(row[2]); add_rub.append(INF)
            h_lp.addRows(
                len(add_rlb), np.array(add_rlb), np.array(add_rub), len(add_inds),
                np.array(add_starts, dtype=np.int32), np.array(add_inds, dtype=np.int32),
                np.array(add_vals, dtype=np.float64),
            )
            h_lp.run()
            if h_lp.modelStatusToString(h_lp.getModelStatus()) != "Optimal":
                break
            cur_lp = h_lp.getInfo().objective_function_value
            if cur_lp - prev_lp < 1e-4 and rnd >= 2:
                prev_lp = cur_lp
                break
            prev_lp = cur_lp

    all_rows = mod["rows"] + extra_rows
    lbs = list(mod["lbs"])
    ubs = list(mod["ubs"])
    costs = mod["costs"]
    # Candidate branching variables: primary x vars first, then y vars
    x_var_list = list(mod["x_idx"].values())
    y_var_list = list(mod["y_idx"].values())

    node_counter = [0]

    def dfs_certify():
        node_counter[0] += 1
        if node_counter[0] > max_nodes:
            raise RuntimeError(f"Exceeded max_nodes={max_nodes} during exact certification")
        h_lp.run()
        st = h_lp.modelStatusToString(h_lp.getModelStatus())
        if st == "Infeasible":
            ray = _extract_farkas_ray(h_lp, len(all_rows))
            if ray is not None:
                # Test both signs in exact arithmetic
                for sign in (1.0, -1.0):
                    cand = [sign * float(v) for v in ray]
                    val = verify_safe_dual_lp([0.0] * len(costs), all_rows, lbs, ubs, cand)
                    if val > 0:
                        return {"type": "leaf", "infeasible": True, "y_dual_sparse": _sparse_dual(cand)}
            # Fallback: use auxiliary Phase-I LP or raise
            raise RuntimeError("Could not extract valid Farkas ray from HiGHS")
        if st != "Optimal":
            raise RuntimeError(f"Unexpected LP status: {st}")
        y_dual = h_lp.getSolution().row_dual
        safe_lb = fraction_to_float_down(verify_safe_dual_lp(costs, all_rows, lbs, ubs, y_dual))
        if safe_lb >= ub_target - eps:
            return {"type": "leaf", "infeasible": False, "y_dual_sparse": _sparse_dual(y_dual)}

        # Pick most fractional unfixed x variable (fallback to y variable)
        col_val = h_lp.getSolution().col_value
        best_var = -1
        best_score = -1.0
        for vlist in (x_var_list, y_var_list):
            for idx in vlist:
                if lbs[idx] < 0.5 and ubs[idx] > 0.5:
                    frac = min(col_val[idx], 1.0 - col_val[idx])
                    if frac > 1e-6:
                        # Prefer most fractional, tie-break by higher cost
                        sc = frac + 1e-6 * costs[idx]
                        if sc > best_score:
                            best_score = sc
                            best_var = idx
            if best_var != -1:
                break
        if best_var == -1:
            # All binary vars are integer — return leaf (may be tight or suboptimal)
            return {"type": "leaf", "infeasible": False, "y_dual_sparse": _sparse_dual(y_dual)}

        # Branch var == 0
        ubs[best_var] = 0.0
        h_lp.changeColBounds(best_var, 0.0, 0.0)
        left_node = dfs_certify()
        ubs[best_var] = 1.0

        # Branch var == 1
        lbs[best_var] = 1.0
        h_lp.changeColBounds(best_var, 1.0, 1.0)
        right_node = dfs_certify()
        lbs[best_var] = 0.0
        h_lp.changeColBounds(best_var, 0.0, 1.0)

        return {"type": "branch", "var": int(best_var), "left": left_node, "right": right_node}

    tree = dfs_certify()
    return {
        "F_lb": int(F_lb),
        "F_ub": int(F_ub) if F_ub is not None else None,
        "rci_witnesses": rci_witnesses,
        "ext_witnesses": ext_witnesses,
        **({"cut_witnesses": cut_witnesses} if cut_witnesses else {}),
        "tree": tree,
        "nodes_explored": node_counter[0],
    }


def generate_certificate(db_path, rid, primal_arcs, ub_target, out_path, eps=1e-4, max_nodes=400):
    t0 = time.time()
    inst = export_instance_from_db(db_path, rid)
    # Strip solver-specific fields from canonical instance block
    inst_clean = {k: inst[k] for k in ("rid", "name", "T", "R", "cap", "topology", "min_f", "max_f",
                                       "VertexC", "E_T", "d2roots", "crossings")}
    cliques = build_crossing_cliques(inst)
    min_f, max_f = inst["min_f"], inst["max_f"]
    if max_f is not None:
        branches = [(f, f) for f in range(min_f, max_f + 1)]
    else:
        branches = [(min_f, min_f), (min_f + 1, min_f + 1), (min_f + 2, None)]

    f_branch_certs = []
    for flb, fub in branches:
        bc = certify_branch_tree(inst, flb, fub, cliques, ub_target=ub_target, eps=eps, max_nodes=max_nodes)
        f_branch_certs.append(bc)

    cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": inst["sha256"],
        "instance": inst_clean,
        "primal_arcs": primal_arcs,
        "clique_witnesses": cliques,
        "f_branches": f_branch_certs,
        "generation_time_s": round(time.time() - t0, 3),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    _write_json_strict(out_path, cert, indent=None)
    # Immediately self-check with zero-trust standalone verifier!
    rep = verify_certificate_file(out_path)
    return rep
