"""Finish VertexC-hashed certificates (all 7), verify against live SQLite DB,
run expanded brute-force (R=1,2; k=3,4,5) + RCI/Ext cert unit test, and write certs/cert_*.json + certs_summary.json (sole certificate writer)."""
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
import os
import random
import subprocess
import sys
import tempfile
import numpy as np
sys.path.insert(0, "src")
from polyhedral_solver import export_instance_from_db, solve_instance
from certify import generate_certificate, certify_branch_tree
from verify_certificate import verify_certificate_file, canonical_sha256
from merge_and_plot import load_merged_by_rid
from verifier import verify_primal, _proper_segment_cross
DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
# 1. Load authoritative merged Phase A + Phase B results
merged = load_merged_by_rid()
# 2. Re-generate all 7 certificates cleanly with VertexC-inclusive SHA-256
print("=== 1. RE-GENERATING & DB-VERIFYING ALL 7 EXACT RATIONAL CERTIFICATES ===", flush=True)
cert_rids = [44414, 45865, 128, 105, 45876, 44774, 34351]
certs_summary = []
for rid in cert_rids:
    r = merged[rid]
    out_path = f"certs/cert_{rid}.json"
    rep = generate_certificate(DB, rid, r["best_arcs"], ub_target=r["our_obj"], out_path=out_path, eps=1e-4, max_nodes=350)
    # Cross-check embedded certificate instance against live SQLite DB!
    inst_db = export_instance_from_db(DB, rid)
    if rep["instance_sha256"] != inst_db["sha256"]:
        raise RuntimeError(f"DB SHA mismatch on {rid}!")
    rep["pub_gap_pct"] = r["pub_gap_pct"]
    rep["pub_best_obj"] = r["pub_best_obj"]
    rep["pub_best_bnd"] = r["pub_best_bnd"]
    certs_summary.append(rep)
    print(f"  [CERT+DB OK] id={rid:5d} {rep['name']:18s} {rep['topology']:8s} k={rep['cap']:2d} | abs_gap={rep['abs_gap_m']:.2e}m leaves={rep['dual_leaves']}D sha={rep['instance_sha256'][:12]}", flush=True)
_write_json_strict("certs_summary.json", certs_summary, indent=2)
# 4. Expanded Brute-Force Unit Test (R=1 and R=2; k=3,4,5; radial & branched) + RCI/Ext certificate test
print("\n=== 3. EXPANDED BRUTE-FORCE (R=1,2; k=3,4,5) + RCI/EXT CERT VERIFIER TEST ===", flush=True)
rng = random.Random(12345)
n_bf_passed = 0
for R in (1, 2):
    for k in (3, 4, 5):
        T = 7
        coords = [(rng.uniform(0, 10), rng.uniform(0, 10)) for _ in range(T)]
        roots = [(5.0, -2.0)] if R == 1 else [(2.0, -2.0), (8.0, 12.0)]
        E_T = []
        for u in range(T):
            for v in range(u + 1, T):
                if rng.random() < 0.65:
                    E_T.append([u, v, math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])])
        crossings = []
        for i in range(len(E_T)):
            u, v, _ = E_T[i]
            for j in range(i + 1, len(E_T)):
                s, t, _ = E_T[j]
                if len({u, v, s, t}) == 4 and _proper_segment_cross(coords[u], coords[v], coords[s], coords[t]):
                    crossings.append([[u, v], [s, t]])
        d2roots = [[math.hypot(coords[u][0] - rx, coords[u][1] - ry) for rx, ry in roots] for u in range(T)]
        for topo in ("radial", "branched"):
            min_f = math.ceil(T / k)
            max_f = min_f + 1 if (R == 1) else None
            inst = dict(
                rid=-100, name=f"bf_R{R}_k{k}_{topo}", T=T, R=R, cap=k, topology=topo,
                min_f=min_f, max_f=max_f, VertexC=coords, E_T=E_T, d2roots=d2roots, crossings=crossings,
                cplex_obj=1e9, cplex_bnd=0.0, cplex_rt=0.0, cplex_arcs=None,
            )
            nbrs = [list(range(-R, 0)) for _ in range(T)]
            for u, v, _ in E_T:
                nbrs[u].append(v); nbrs[v].append(u)
            best_bf = [float("inf")]
            def rec(u, arcs):
                if u == T:
                    ok, rep = verify_primal(inst, arcs, check_exact_geometry=True)
                    if ok and rep["cost_float"] < best_bf[0]:
                        best_bf[0] = rep["cost_float"]
                    return
                for v in nbrs[u]:
                    arcs.append([u, v]); rec(u + 1, arcs); arcs.pop()
            rec(0, [])
            if best_bf[0] == float("inf"):
                continue
            res = solve_instance(inst, time_limit=15.0, threads=1)
            if not (res["closed"] and abs(res["our_obj"] - best_bf[0]) < 1e-7):
                raise RuntimeError(f"BF mismatch on R={R} k={k} {topo}")
            n_bf_passed += 1
if n_bf_passed != 12:
    raise RuntimeError(f"Expected 12/12 brute-force exactness instances, got {n_bf_passed}")
print(f"[PASS] Expanded brute-force exactness unit test passed across {n_bf_passed}/12 instances (R in {{1,2}}, k in {{3,4,5}}, radial & branched)!", flush=True)
# Exercise RCI + Extended Capacity Cut reconstruction inside verify_certificate.py explicitly!
# Take Horns Rev 1 id=44414 cert, inject a valid RCI witness S=[0,1,2,3,4,5,6] and valid Ext witness ([0,1,2,3,4,5,6], 1, 3) into a test copy and verify!
c_test = json.load(open("certs/cert_44414.json"))
c_test["f_branches"][0]["rci_witnesses"] = [[0, 1, 2, 3, 4, 5, 6]]
c_test["f_branches"][0]["ext_witnesses"] = [[[0, 1, 2, 3, 4, 5, 6], 1, 3]]
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as _tf:
    _tmp_rci_path = _tf.name
try:
    _write_json_strict(_tmp_rci_path, c_test, indent=None)
    rep_test = verify_certificate_file(_tmp_rci_path)
    if not (rep_test["n_rci"] == 1 and rep_test["n_ext"] == 1 and rep_test["abs_gap_m"] < 1e-9):
        raise RuntimeError(f"Expected n_rci=1, n_ext=1, gap<1e-9; got {rep_test}")
finally:
    if os.path.exists(_tmp_rci_path):
        os.unlink(_tmp_rci_path)
print("[PASS] RCI + Extended Capacity Cut witness reconstruction inside verify_certificate.py verified cleanly!", flush=True)
