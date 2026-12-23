"""Adversarial security & regression test suite for standalone src/verify_certificate.py."""
import copy
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, "src")
from verify_certificate import canonical_sha256, verify_certificate_file


PASS_COUNT = 0


def _record_pass(msg):
    global PASS_COUNT
    PASS_COUNT += 1
    print(msg)


def expect_reject(cert_obj, label, allow_nan=False, expected_substr=None):
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(cert_obj, tf, allow_nan=allow_nan)
            path = tf.name
        try:
            verify_certificate_file(path)
        except ValueError as e:
            if expected_substr is not None and expected_substr.lower() not in str(e).lower():
                raise SystemExit(f"[FAIL] {label} rejected for unexpected reason: {e!r} (expected substring {expected_substr!r})")
            _record_pass(f"[PASS REJECT] {label}: {e}")
            return
        raise SystemExit(f"[FAIL] Verifier ACCEPTED adversarial forgery: {label}!")
    finally:
        if path and os.path.exists(path):
            os.unlink(path)


def main():
    base = json.load(open("certs/cert_128.json"))

    # 1. Duplicate edge in E_T forgery (M1 regression!)
    dup_inst = {
        "rid": 1, "name": "DupEdgeTest", "T": 2, "R": 1, "cap": 2, "topology": "branched",
        "min_f": 1, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]],
        "E_T": [[0, 1, 1.0], [0, 1, 1.0]],
        "d2roots": [[10.0], [10.0]],
        "crossings": [],
    }
    c_dup = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(dup_inst),
        "instance": dup_inst,
        "primal_arcs": [[0, -1], [1, -1]],
        "clique_witnesses": [],
        "f_branches": [],
    }
    expect_reject(c_dup, "duplicate edge in E_T", expected_substr="duplicate")

    # 2. Non-integer feeder-count gap forgery on cert_128: [15, 15.5] and [16.5, None]
    c1 = copy.deepcopy(base)
    c1["f_branches"][0]["F_ub"] = 15.5
    c1["f_branches"][1]["F_lb"] = 16.5
    expect_reject(c1, "cert_128 float F_lb/F_ub skipping F=16", expected_substr="exact int")

    # 3. Float T=80.0 (must raise ValueError, not TypeError!)
    c_ft = copy.deepcopy(base)
    c_ft["instance"]["T"] = 80.0
    c_ft["instance_sha256"] = canonical_sha256(c_ft["instance"])
    expect_reject(c_ft, "cert_128 float T=80.0", expected_substr="exact int")

    # 4. Float min_f=14.0
    c2 = copy.deepcopy(base)
    c2["instance"]["min_f"] = 14.0
    c2["instance_sha256"] = canonical_sha256(c2["instance"])
    expect_reject(c2, "cert_128 float min_f=14.0", expected_substr="exact int")

    # 5. Bool masquerading as int
    c3 = copy.deepcopy(base)
    c3["instance"]["min_f"] = True
    c3["instance_sha256"] = canonical_sha256(c3["instance"])
    expect_reject(c3, "cert_128 bool min_f=True", expected_substr="exact int")

    # 6. Invalid topology enum after rehashing
    c4 = copy.deepcopy(base)
    c4["instance"]["topology"] = "banana"
    c4["instance_sha256"] = canonical_sha256(c4["instance"])
    expect_reject(c4, "cert_128 invalid topology=banana", expected_substr="topology")

    # 7. Relabelled rid without rehashing
    c5 = copy.deepcopy(base)
    c5["instance"]["rid"] = 99999
    expect_reject(c5, "cert_128 relabelled rid=99999", expected_substr="sha-256")

    # 8. Dropped F-branch
    c6 = copy.deepcopy(base)
    c6["f_branches"] = [c6["f_branches"][0]]
    expect_reject(c6, "cert_128 dropped F-branch", expected_substr="unbounded")

    # 9. Overlapping F-branches
    c7 = copy.deepcopy(base)
    c7["f_branches"].append(copy.deepcopy(c7["f_branches"][0]))
    expect_reject(c7, "cert_128 overlapping F-branches", expected_substr="f-partition")

    # 10. Altered primal (missing arc)
    c8 = copy.deepcopy(base)
    c8["primal_arcs"] = c8["primal_arcs"][:-1]
    expect_reject(c8, "cert_128 altered primal", expected_substr="expected 80 arcs")

    # 11. Altered dual (zeroed out -> UB - LB > 1e-4)
    c9 = copy.deepcopy(base)
    def _zero_leaf(node):
        if node["type"] == "leaf":
            node["y_dual_sparse"] = []
        elif node["type"] == "branch":
            _zero_leaf(node["left"])
            _zero_leaf(node["right"])
    _zero_leaf(c9["f_branches"][0]["tree"])
    expect_reject(c9, "cert_128 zeroed dual leaf", expected_substr="gap too large")

    # 12. Infinite dual multiplier (must raise ValueError, not OverflowError!)
    c10 = copy.deepcopy(base)
    def _inf_leaf(node):
        if node["type"] == "leaf":
            node["y_dual_sparse"] = [[0, float("inf")]]
        elif node["type"] == "branch":
            _inf_leaf(node["left"])
    _inf_leaf(c10["f_branches"][0]["tree"])
    expect_reject(c10, "cert_128 infinite dual multiplier", allow_nan=True, expected_substr="non-rfc-8259")

    # 13. Zero CLI arguments must exit non-zero
    p = subprocess.run([sys.executable, "-O", "src/verify_certificate.py"], capture_output=True, text=True)
    if p.returncode == 0:
        raise SystemExit("[FAIL] verify_certificate.py exited 0 with no arguments!")
    _record_pass(f"[PASS REJECT] zero CLI args -> exit {p.returncode}: {p.stderr.strip()}")

    # 14. Deep 1500-level branch chain must reject cleanly with ValueError (zero RecursionError!)
    c_deep = copy.deepcopy(base)
    c_deep["f_branches"][0]["tree"] = "__DEEP_CHAIN__"
    raw = json.dumps(c_deep, allow_nan=False)
    # Build 1500-deep tree JSON string iteratively
    parts = []
    for depth_i in range(1500):
        parts.append(f'{{"type":"branch","var":{depth_i},"left":{{"type":"leaf","y_dual_sparse":[]}},"right":')
    parts.append('{"type":"leaf","y_dual_sparse":[]}')
    parts.append('}' * 1500)
    deep_raw = raw.replace('"__DEEP_CHAIN__"', "".join(parts), 1)
    p14 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(deep_raw)
            p14 = tf.name
        try:
            verify_certificate_file(p14)
        except ValueError as e:
            _record_pass(f"[PASS REJECT] cert_128 1500-level deep branch chain (no RecursionError): {e}")
        else:
            raise SystemExit("[FAIL] Verifier ACCEPTED 1500-level deep branch chain!")
    finally:
        if p14 and os.path.exists(p14):
            os.unlink(p14)

    # 15. Invalid row index with zero multiplier must still be rejected cleanly
    c_zidx = copy.deepcopy(base)
    def _inject_bad_zero(node):
        if node["type"] == "leaf":
            node["y_dual_sparse"].append(["garbage", 0.0])
            return True
        if node["type"] == "branch":
            return _inject_bad_zero(node["left"]) or _inject_bad_zero(node["right"])
        return False
    _inject_bad_zero(c_zidx["f_branches"][0]["tree"])
    expect_reject(c_zidx, "cert_128 bad row index with zero dual multiplier", expected_substr="row index")

    # 16. B1 regression: 2-terminal suboptimal incumbent within 1e-4m must NOT claim exact_zero_gap!
    b1_inst = {
        "rid": 2, "name": "SuboptTolTest", "T": 2, "R": 1, "cap": 2, "topology": "radial",
        "min_f": 1, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]],
        "E_T": [[0, 1, 10.0 - 2.0**-15]],
        "d2roots": [[10.0], [10.0]],
        "crossings": [],
    }
    b1_cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(b1_inst),
        "instance": b1_inst,
        "primal_arcs": [[0, -1], [1, -1]],
        "clique_witnesses": [],
        "f_branches": [
            {"F_lb": 1, "F_ub": 1, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 10.0 - 2.0**-15], [6, 10.0 - 2.0**-15]]}},
            {"F_lb": 2, "F_ub": 2, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 10.0 - 2.0**-15], [6, 10.0 - 2.0**-15]]}},
        ],
    }
    p16 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(b1_cert, tf, allow_nan=False)
            p16 = tf.name
        rep16 = verify_certificate_file(p16)
        if rep16["exact_zero_gap"] or rep16["certification_status"] != "certified_bound_tol_1e-4m":
            raise SystemExit(f"[FAIL] B1 regression: positive gap falsely labeled exact: {rep16}")
        _record_pass(f"[PASS B1 CHECK] suboptimal within 1e-4m properly labeled {rep16['certification_status']} (exact_zero_gap={rep16['exact_zero_gap']}, gap={rep16['abs_gap_m']:.6e} m)")
    finally:
        if p16 and os.path.exists(p16):
            os.unlink(p16)

    # 17. M1 regression: forged min_f=2 > ceil(T/cap)=1 under standard mode must be rejected!
    m1_inst = {
        "rid": 3, "name": "ForgedMinFTest", "T": 2, "R": 1, "cap": 2, "topology": "radial",
        "min_f": 2, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]],
        "E_T": [[0, 1, 1.0]],
        "d2roots": [[10.0], [10.0]],
        "crossings": [],
    }
    m1_cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(m1_inst),
        "instance": m1_inst,
        "primal_arcs": [[0, -1], [1, -1]],
        "clique_witnesses": [],
        "f_branches": [{"F_lb": 2, "F_ub": 2, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 10.0 - 2.0**-15], [6, 10.0 - 2.0**-15]]}}],
    }
    expect_reject(m1_cert, "M1 forged min_f=2 != ceil(T/cap)=1 under standard domain", expected_substr="derived ceil")

    # 18. m3 regression: unsupported schema rejected
    c_sch = copy.deepcopy(base)
    c_sch["schema"] = "unsupported-v99"
    expect_reject(c_sch, "m3 unsupported certificate schema", expected_substr="unsupported certificate schema")

    # 19. m3 regression: duplicate JSON key rejected
    p19 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            raw = json.dumps(base, allow_nan=False)
            tf.write(raw[:-1] + ',"schema":"dk9-optiwindnet-exact-cert-v1"}')
            p19 = tf.name
        try:
            verify_certificate_file(p19)
        except ValueError as e:
            _record_pass(f"[PASS REJECT] m3 duplicate JSON key: {e}")
        else:
            raise SystemExit("[FAIL] Verifier accepted duplicate JSON key!")
    finally:
        if p19 and os.path.exists(p19):
            os.unlink(p19)

    # 20. m3 regression: non-finite metadata constant (NaN) rejected
    c_nan = copy.deepcopy(base)
    c_nan["generation_time_s"] = float("nan")
    expect_reject(c_nan, "m3 non-finite unused metadata NaN", allow_nan=True, expected_substr="non-rfc-8259")

    # 21. Minor 1 regression: explicit_fixed feeder_domain_mode works cleanly (valid passes; max_f != min_f raises ValueError)
    ef_inst = {
        "rid": 4, "name": "ExplicitFixedTest", "T": 2, "R": 1, "cap": 2, "topology": "radial",
        "min_f": 2, "max_f": 2, "feeder_domain_mode": "explicit_fixed",
        "VertexC": [[0.0, 0.0], [1.0, 0.0]], "E_T": [[0, 1, 1.0]], "d2roots": [[10.0], [10.0]], "crossings": [],
    }
    ef_bad = copy.deepcopy(ef_inst); ef_bad["max_f"] = None
    ef_bad_cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(ef_bad),
        "instance": ef_bad, "primal_arcs": [[0, -1], [1, -1]], "clique_witnesses": [],
        "f_branches": [{"F_lb": 2, "F_ub": None, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 10.0], [6, 10.0]]}}],
    }
    expect_reject(ef_bad_cert, "explicit_fixed with max_f != min_f (clean ValueError, no UnboundLocalError)", expected_substr="explicit_fixed")
    ef_ok_cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(ef_inst),
        "instance": ef_inst, "primal_arcs": [[0, -1], [1, -1]], "clique_witnesses": [],
        "f_branches": [{"F_lb": 2, "F_ub": 2, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[7, 10.0]]}}],
    }
    p21 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(ef_ok_cert, tf, allow_nan=False)
            p21 = tf.name
        rep21 = verify_certificate_file(p21)
        if rep21["feeder_domain_mode"] != "explicit_fixed" or not rep21["exact_zero_gap"]:
            raise SystemExit(f"[FAIL] explicit_fixed valid check failed: {rep21}")
        _record_pass(f"[PASS ACCEPT] explicit_fixed valid F=[{rep21['min_f']},{rep21['max_f']}] labeled {rep21['feeder_domain_mode']} (exact_zero_gap={rep21['exact_zero_gap']})")
    finally:
        if p21 and os.path.exists(p21):
            os.unlink(p21)

    # 22. Minor 3 regression: 1e999 in unused metadata field parses to inf -> rejected cleanly with ValueError!
    p22 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            raw = json.dumps(base, allow_nan=False)
            tf.write(raw[:-1] + ',"unused_huge":1e999}')
            p22 = tf.name
        try:
            verify_certificate_file(p22)
        except ValueError as e:
            _record_pass(f"[PASS REJECT] 1e999 unused field (overflow-to-inf): {e}")
        else:
            raise SystemExit("[FAIL] Verifier accepted 1e999 in unused field!")
    finally:
        if p22 and os.path.exists(p22):
            os.unlink(p22)

    # 23. MAJOR 1 regression: 0.1 + 0.2 binary64 outward rounding guarantee (lb_exact <= exact LB, ub_exact >= exact UB)
    from fractions import Fraction as _F
    o12_inst = {
        "rid": 5, "name": "OutwardRoundTest", "T": 2, "R": 1, "cap": 2, "topology": "radial",
        "min_f": 1, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]], "E_T": [[0, 1, 0.1]], "d2roots": [[0.2], [10.0]], "crossings": [],
    }
    o12_cert = {
        "schema": "dk9-optiwindnet-exact-cert-v1",
        "instance_sha256": canonical_sha256(o12_inst),
        "instance": o12_inst, "primal_arcs": [[0, -1], [1, 0]], "clique_witnesses": [],
        "f_branches": [
            {"F_lb": 1, "F_ub": 1, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 0.1], [6, 0.1], [7, 0.1]]}},
            {"F_lb": 2, "F_ub": 2, "rci_witnesses": [], "ext_witnesses": [], "tree": {"type": "leaf", "y_dual_sparse": [[5, 0.1], [6, 0.1], [7, 0.1]]}},
        ],
    }
    p23 = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(o12_cert, tf, allow_nan=False)
            p23 = tf.name
        rep23 = verify_certificate_file(p23)
        ub_r = _F(rep23["ub_exact_rational"])
        lb_r = _F(rep23["lb_exact_rational"])
        if _F(rep23["lb_exact"]) > lb_r or _F(rep23["ub_exact"]) < ub_r:
            raise SystemExit(f"[FAIL] Inward rounding detected: {rep23}")
        _record_pass(f"[PASS OUTWARD ROUNDING] 0.1+0.2 exact={ub_r} | lb_float<=lb_exact & ub_float>=ub_exact verified!")
    finally:
        if p23 and os.path.exists(p23):
            os.unlink(p23)

    # 24. Forged crossing clique witness (non-crossing pair claimed as clique)
    c24 = copy.deepcopy(base)
    xing_pairs = set()
    for x in c24["instance"]["crossings"]:
        if len(x) == 2:
            xing_pairs.add(tuple(sorted((tuple(x[0]), tuple(x[1])))))
    e0 = tuple(c24["instance"]["E_T"][0][:2])
    e_nonx = next(tuple(e[:2]) for e in c24["instance"]["E_T"][1:] if tuple(sorted((e0, tuple(e[:2])))) not in xing_pairs)
    c24["clique_witnesses"].append([list(e0), list(e_nonx)])
    expect_reject(c24, "forged non-crossing clique witness", expected_substr="clique")

    # 25. Forged RCI witness (out-of-range node index)
    c25 = copy.deepcopy(base)
    c25["f_branches"][0]["rci_witnesses"] = [[0, 1, 99999]]
    expect_reject(c25, "forged out-of-range RCI witness", expected_substr="rci")

    # 26. Forged extended-cut witness (invalid divisor b=0)
    c26 = copy.deepcopy(base)
    c26["f_branches"][0]["ext_witnesses"] = [[[0, 1, 2], 1, 0]]
    expect_reject(c26, "forged invalid extended-cut witness (b=0)", expected_substr="ext")

    # 27. Forged ordered cut_witnesses RCI entry (using cert_45865 which exercises cut_witnesses!)
    c_cw = json.load(open("certs/cert_45865.json"))
    c27 = copy.deepcopy(c_cw)
    c27["f_branches"][0]["cut_witnesses"].append(["rci", [0, 1, 99999]])
    c27["f_branches"][0]["rci_witnesses"].append([0, 1, 99999])
    expect_reject(c27, "forged cut_witnesses RCI entry", expected_substr="rci vertex out of bounds")

    # 28. Forged ordered cut_witnesses Ext entry (invalid divisor b=0)
    c28 = copy.deepcopy(c_cw)
    c28["f_branches"][0]["cut_witnesses"].append(["ext", [0, 1, 2], 1, 0])
    c28["f_branches"][0]["ext_witnesses"].append([[0, 1, 2], 1, 0])
    expect_reject(c28, "forged cut_witnesses Ext entry (b=0)", expected_substr="invalid extended cut multiplier")

    # 29. Unused legacy rci_witnesses non-empty alongside cut_witnesses
    c29 = copy.deepcopy(c_cw)
    c29["f_branches"][0]["rci_witnesses"] = [[0, 1, 99999]]
    expect_reject(c29, "mismatched legacy rci_witnesses alongside cut_witnesses", expected_substr="mismatch cut_witnesses")

    # 30. Empty legacy rci_witnesses alongside non-empty cut_witnesses must also be rejected
    c30 = copy.deepcopy(c_cw)
    c30["f_branches"][0]["rci_witnesses"] = []
    expect_reject(c30, "empty legacy rci_witnesses alongside non-empty cut_witnesses", expected_substr="mismatch cut_witnesses")

    # 31. Astra MINOR 1: float vertex 4.0 in legacy rci_witnesses rejected!
    c31 = copy.deepcopy(c_cw)
    c31["f_branches"][0]["rci_witnesses"][0][0] = float(c31["f_branches"][0]["rci_witnesses"][0][0])
    expect_reject(c31, "float vertex in legacy rci_witnesses", expected_substr="exact int")

    # 32. Astra MINOR 1: bool True in legacy ext_witnesses rejected!
    c32 = copy.deepcopy(c_cw)
    c32["f_branches"][0]["ext_witnesses"][0][1] = True
    expect_reject(c32, "bool multiplier in legacy ext_witnesses", expected_substr="exact int")

    # 33. Astra MINOR 2: cap=1 outside physical WFCRP domain (k >= 2) rejected!
    cap1_inst = {
        "rid": 6, "name": "Cap1Test", "T": 2, "R": 1, "cap": 1, "topology": "radial",
        "min_f": 2, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]], "E_T": [[0, 1, 1.0]], "d2roots": [[10.0], [10.0]], "crossings": [],
    }
    c33 = {
        "schema": "dk9-optiwindnet-exact-cert-v1", "instance_sha256": canonical_sha256(cap1_inst),
        "instance": cap1_inst, "primal_arcs": [[0, -1], [1, -1]], "clique_witnesses": [], "f_branches": [],
    }
    expect_reject(c33, "cap=1 outside physical k>=2 domain", expected_substr="cap must be >= 2")

    # 34. Astra MINOR 2: non-positive edge length rejected!
    neg_inst = {
        "rid": 7, "name": "NegLenTest", "T": 2, "R": 1, "cap": 2, "topology": "radial",
        "min_f": 1, "max_f": 2,
        "VertexC": [[0.0, 0.0], [1.0, 0.0]], "E_T": [[0, 1, -1.0]], "d2roots": [[10.0], [10.0]], "crossings": [],
    }
    c34 = {
        "schema": "dk9-optiwindnet-exact-cert-v1", "instance_sha256": canonical_sha256(neg_inst),
        "instance": neg_inst, "primal_arcs": [[0, -1], [1, -1]], "clique_witnesses": [], "f_branches": [],
    }
    expect_reject(c34, "negative terminal edge length", expected_substr="strictly positive")

    if PASS_COUNT != 35:
        raise SystemExit(f"[FAIL] Expected 35 security checks, ran {PASS_COUNT}")
    print(f"ALL {PASS_COUNT}/{PASS_COUNT} ADVERSARIAL VERIFIER SECURITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
