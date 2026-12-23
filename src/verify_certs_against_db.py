"""Independently verify standalone exact rational certificates directly against the live Zenodo OptiWindNet RouteSets v5 SQLite DB."""
import glob
import io
import json
import math
import sqlite3
import sys

import networkx as nx
import numpy as np
from optiwindnet.crossings import edgeset_edgeXing_iter
from optiwindnet.mesh import make_planar_embedding

sys.path.insert(0, "src")
from verify_certificate import canonical_sha256, _load_json_strict

DB = "data/optiwindnet-routesets-r26.12-v5.sqlite"
FIELDS = ("rid", "name", "T", "R", "cap", "topology", "min_f", "max_f", "VertexC", "E_T", "d2roots", "crossings")


def load_raw_instance_from_sqlite(db_path, rid):
    """Directly reconstruct canonical MILP instance from raw SQLite tables without importing polyhedral_solver."""
    con = sqlite3.connect(db_path)
    row = con.execute("""
        SELECT n.name, t.T, t.coords, ro.R, ro.coords, b.B, b.coords, b.constraint_groups, b.constraint_vertices,
               c.topology, c.capacity, c.feeder_route, c.feeders, c.max_feeders,
               c.substation_feeders, c.max_substation_feeders, c.max_substation_loads, c.balanced, c.max_link_length
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN terminalset t ON n.terminals_id=t.digest
        JOIN rootset ro ON n.roots_id=ro.digest
        LEFT JOIN boundaryset b ON n.boundaries_id=b.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        WHERE r.id=?
    """, (rid,)).fetchone()
    con.close()
    if row is None:
        raise ValueError(f"rid={rid} not found in SQLite DB {db_path}")
    (name, T, tcoords, R, rcoords, B, bcoords, cgroups, cverts,
     topo, cap, fr, feeders_c, mf, sub_f, max_sub_f, max_sub_l, balanced, max_ll) = row
    if fr != "segmented" or balanced != 0 or any(x is not None for x in (sub_f, max_sub_f, max_sub_l, max_ll)):
        raise ValueError(f"Unsupported DB constraints on rid={rid}: fr={fr}, balanced={balanced}")

    tc = np.load(io.BytesIO(tcoords))
    rc = np.load(io.BytesIO(rcoords))
    bc = np.load(io.BytesIO(bcoords)) if bcoords else np.empty((0, 2))
    L = nx.Graph(T=T, R=R, B=B or 0, name=name)
    L.graph["VertexC"] = np.vstack([tc, bc, rc])
    if B:
        cg = json.loads(cgroups)
        cv = json.loads(cverts)
        L.graph["border"] = np.array(cv[:cg[0]], dtype=int) + T
        obs = []
        off = cg[0]
        for sz in cg[1:]:
            obs.append(np.array(cv[off:off + sz], dtype=int) + T)
            off += sz
        if obs:
            L.graph["obstacles"] = obs
    L.add_nodes_from(range(T), kind="wtg")
    L.add_nodes_from(range(-R, 0), kind="oss")
    _, A = make_planar_embedding(L)
    A_T = nx.subgraph_view(A, filter_node=lambda n: n >= 0)
    d2r = A.graph["d2roots"]

    E_T = sorted([[min(int(u), int(v)), max(int(u), int(v)), float(A_T[u][v]["length"])] for u, v in A_T.edges()])
    d2roots_list = [[float(d2r[u, r]) for r in range(-R, 0)] for u in range(T)]
    crossings = [[[min(int(u), int(v)), max(int(u), int(v))] for u, v in xing]
                 for xing in edgeset_edgeXing_iter(A.graph["diagonals"])]

    min_f = math.ceil(T / cap)
    if feeders_c is not None:
        s = json.loads(feeders_c) if isinstance(feeders_c, str) else feeders_c
        if isinstance(s, str) and s.startswith("min"):
            min_f = min_f + (int(s.split("+")[1]) if "+" in s else 0)
            max_f = min_f
        else:
            min_f = int(s)
            max_f = int(s)
    elif mf is None:
        max_f = None
    else:
        s = json.loads(mf) if isinstance(mf, str) else mf
        if isinstance(s, str) and s.startswith("min"):
            max_f = min_f + (int(s.split("+")[1]) if "+" in s else 0)
        else:
            max_f = int(s)

    # Also cross-check direct Euclidean lower bounds for every terminal edge and substation distance
    for u, v, length in E_T:
        eucl = math.hypot(float(tc[u, 0] - tc[v, 0]), float(tc[u, 1] - tc[v, 1]))
        if length + 1e-9 < eucl:
            raise ValueError(f"Edge ({u},{v}) length {length} < Euclidean distance {eucl} on rid={rid}")
    for u in range(T):
        for r_idx in range(R):
            eucl_r = math.hypot(float(tc[u, 0] - rc[r_idx, 0]), float(tc[u, 1] - rc[r_idx, 1]))
            if d2roots_list[u][r_idx] + 1e-9 < eucl_r:
                raise ValueError(f"Root dist ({u},{r_idx}) < Euclidean distance on rid={rid}")

    return {
        "rid": int(rid),
        "name": str(name),
        "T": int(T),
        "R": int(R),
        "cap": int(cap),
        "topology": str(topo),
        "min_f": int(min_f),
        "max_f": None if max_f is None else int(max_f),
        "VertexC": [[float(tc[u, 0]), float(tc[u, 1])] for u in range(T)],
        "E_T": E_T,
        "d2roots": d2roots_list,
        "crossings": crossings,
    }


def main():
    paths = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob("certs/cert_*.json"))
    if not paths:
        raise SystemExit("No certificate files provided.")
    for p in paths:
        cert = _load_json_strict(p)
        inst_c = cert["instance"]
        rid = inst_c["rid"]
        inst_db = load_raw_instance_from_sqlite(DB, rid)
        for k in FIELDS:
            if inst_c.get(k) != inst_db.get(k):
                raise ValueError(f"{p} (rid={rid}): field {k!r} mismatch against live SQLite DB!")
        h_c = canonical_sha256(inst_c)
        h_db = canonical_sha256(inst_db)
        if cert["instance_sha256"] != h_c or h_c != h_db:
            raise ValueError(f"{p} (rid={rid}): SHA-256 mismatch ({cert['instance_sha256']} vs {h_db})")
        print(f"DB-MATCH OK: {p} | rid={rid} ({inst_c['name']}) | sha256={h_db[:16]}...")
    print(f"ALL {len(paths)}/{len(paths)} CERTIFICATES MATCH LIVE SQLITE DB BIT-FOR-BIT (INDEPENDENT DIRECT SQLITE RECONSTRUCTION).")


if __name__ == "__main__":
    main()
