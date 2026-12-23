import io, sqlite3, json, math, time
import numpy as np
import networkx as nx
import highspy
from optiwindnet.mesh import make_planar_embedding
from optiwindnet.crossings import edgeset_edgeXing_iter

def load_instance(db_path, rid):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    row = cur.execute("""
        SELECT n.name, t.T, t.coords, ro.R, ro.coords, b.B, b.coords, b.constraint_groups, b.constraint_vertices,
               c.topology, c.capacity, c.feeder_route, c.max_feeders, r.objective, r.bound, r.length, r.runtime
        FROM routeset r
        JOIN nodeset n ON r.nodes_id=n.digest
        JOIN terminalset t ON n.terminals_id=t.digest
        JOIN rootset ro ON n.roots_id=ro.digest
        LEFT JOIN boundaryset b ON n.boundaries_id=b.digest
        JOIN constraintset c ON r.constraints_id=c.digest
        WHERE r.id=?
    """, (rid,)).fetchone()
    con.close()
    name, T, tcoords, R, rcoords, B, bcoords, cgroups, cverts, topo, cap, fr, mf, obj, bnd, Llen, rt = row
    tc = np.load(io.BytesIO(tcoords))
    rc = np.load(io.BytesIO(rcoords))
    bc = np.load(io.BytesIO(bcoords)) if bcoords else np.empty((0, 2))
    L = nx.Graph(T=T, R=R, B=B or 0, name=name)
    VertexC = np.vstack([tc, bc, rc])
    L.graph["VertexC"] = VertexC
    if B:
        cg = json.loads(cgroups)
        cv = json.loads(cverts)
        L.graph["border"] = np.array(cv[:cg[0]], dtype=int) + T
        obs = []
        off = cg[0]
        for sz in cg[1:]:
            obs.append(np.array(cv[off:off+sz], dtype=int) + T)
            off += sz
        if obs:
            L.graph["obstacles"] = obs
    L.add_nodes_from(range(T), kind="wtg")
    L.add_nodes_from(range(-R, 0), kind="oss")
    P, A = make_planar_embedding(L)
    min_f = math.ceil(T / cap)
    if mf is None:
        max_f = None
    else:
        s = json.loads(mf) if isinstance(mf, str) else mf
        if isinstance(s, str) and s.startswith("min"):
            add = int(s.split("+")[1]) if "+" in s else 0
            max_f = min_f + add
        else:
            max_f = int(s)
    return dict(rid=rid, name=name, T=T, R=R, topo=topo, cap=cap, min_f=min_f, max_f=max_f,
                cplex_obj=obj, cplex_bnd=bnd, cplex_rt=rt, A=A, VertexC=VertexC)

def solve_load_indexed(inst, time_limit=30.0, lp_only=False):
    t0 = time.time()
    A = inst["A"]
    T, R, k, topo = inst["T"], inst["R"], inst["cap"], inst["topo"]
    A_T = nx.subgraph_view(A, filter_node=lambda n: n >= 0)
    d2r = A.graph["d2roots"]
    E_undir = list(A_T.edges())
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("threads", 4)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-6)
    
    # Build load-indexed variables y[(u, v, q)] for q=1..k-1 (term-term) and q=1..k (term-root)
    # Wait: also keep x[(u,v)] = sum_q y[(u,v,q)] implicitly or explicitly
    y_idx = {}
    costs = []
    lbs = []
    ubs = []
    vtypes = []
    
    def add_var(cost, lb=0.0, ub=1.0, binary=True):
        idx = len(costs)
        costs.append(cost)
        lbs.append(lb)
        ubs.append(ub)
        vtypes.append(highspy.HighsVarType.kInteger if (binary and not lp_only) else highspy.HighsVarType.kContinuous)
        return idx

    # x_idx[(u, v)] binary (or continuous in LP)
    x_idx = {}
    for u, v in E_undir:
        w = float(A_T[u][v]["length"])
        x_idx[(u, v)] = add_var(w, 0.0, 1.0, True)
        x_idx[(v, u)] = add_var(w, 0.0, 1.0, True)
    for t in range(T):
        for r in range(-R, 0):
            w = float(d2r[t, r])
            x_idx[(t, r)] = add_var(w, 0.0, 1.0, True)

    # Load-indexed y[(u,v,q)]: for radial, y can be continuous if x is binary (actually binary y helps branching or continuous? Let us make y binary for radial, or continuous!)
    # In radial, y binary is exact and fast; in branched, y[(u,v,q)] = indicator that arc (u,v) carries load q!
    # Wait: in branched, is load-indexed y[(u,v,q)] exact if we enforce:
    #   sum_q y[u,v,q] = x[u,v]
    #   sum_v sum_q q*y[u,v,q] - sum_w sum_q q*y[w,u,q] = 1
    #   and load packing: for every u and p in 1..k-1:
    #     if u has incoming load p, outgoing load >= p+1 -> wait: what if u has TWO children of load 1? Outgoing load = 3!
    #     In general, for ANY threshold m in 1..k-1:
    #       sum_{w in N(u)} sum_{q=m}^{k-1} floor(q/m) * ... even simpler:
    #       Let z[u, q] = sum_{v} y[u, v, q] be the indicator that u has subtree size q.
    #       Then for every p >= 1: sum_{w} y[w, u, p] <= sum_{q=p+1}^{k} floor((q-1)/p) * z[u, q] !!
    #       Check! If u has subtree size q, the sum of children sizes is q-1, so at most floor((q-1)/p) children can have size >= p!!
    #       Wait: EVEN BETTER: sum_{w} sum_{r >= p} y[w, u, r] <= sum_{q=p+1}^{k} floor((q-1)/p) * z[u, q] !!
    #       Check validity: if a node u has subtree size q, how many children can have subtree size >= p?
    #       Each such child contributes >= p to the total incoming load (q-1), so there are at most floor((q-1)/p) such children!
    #       And for p=1: in-degree(u) <= q - 1!
    for u, v in E_undir:
        for d_u, d_v in ((u, v), (v, u)):
            for q in range(1, k):
                y_idx[(d_u, d_v, q)] = add_var(0.0, 0.0, 1.0, True if topo == "radial" else False)
    for t in range(T):
        for r in range(-R, 0):
            for q in range(1, k + 1):
                y_idx[(t, r, q)] = add_var(0.0, 0.0, 1.0, True if topo == "radial" else False)

    nvars = len(costs)
    h.addCols(nvars, np.array(costs), np.array(lbs), np.array(ubs), 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
    if not lp_only:
        h.changeColsIntegrality(nvars, np.arange(nvars, dtype=np.int32), np.array(vtypes))

    rows_lb, rows_ub, row_starts, col_inds, col_vals = [], [], [], [], []
    def add_row(inds, vals, lb, ub):
        row_starts.append(len(col_inds))
        col_inds.extend(inds)
        col_vals.extend(vals)
        rows_lb.append(lb)
        rows_ub.append(ub)

    # Link x = sum_q y
    for u, v in E_undir:
        for d_u, d_v in ((u, v), (v, u)):
            inds = [x_idx[(d_u, d_v)]] + [y_idx[(d_u, d_v, q)] for q in range(1, k)]
            vals = [-1.0] + [1.0] * (k - 1)
            add_row(inds, vals, 0.0, 0.0)
        # single dir link
        add_row([x_idx[(u, v)], x_idx[(v, u)]], [1.0, 1.0], -highspy.kHighsInf, 1.0)
    for t in range(T):
        for r in range(-R, 0):
            inds = [x_idx[(t, r)]] + [y_idx[(t, r, q)] for q in range(1, k + 1)]
            vals = [-1.0] + [1.0] * k
            add_row(inds, vals, 0.0, 0.0)

    # Single out link per terminal
    for u in range(T):
        nbrs = list(A_T.neighbors(u))
        inds = [x_idx[(u, v)] for v in nbrs] + [x_idx[(u, r)] for r in range(-R, 0)]
        add_row(inds, [1.0]*len(inds), 1.0, 1.0)

    # Feeder bounds
    f_inds = [x_idx[(t, r)] for t in range(T) for r in range(-R, 0)]
    add_row(f_inds, [1.0]*len(f_inds), float(inst["min_f"]), float(inst["max_f"]) if inst["max_f"] is not None else highspy.kHighsInf)

    # Crossing constraints (exact OptiWindNet edgeset_edgeXing_iter)
    for xing in edgeset_edgeXing_iter(A.graph["diagonals"]):
        inds = []
        for u, v in xing:
            inds.append(x_idx[(u, v)])
            inds.append(x_idx[(v, u)])
        add_row(inds, [1.0]*len(inds), -highspy.kHighsInf, 1.0)

    if topo == "radial":
        # Exact layered DAG flow conservation!
        for u in range(T):
            nbrs = list(A_T.neighbors(u))
            # q >= 2: sum_v y[u,v,q] - sum_w y[w,u,q-1] == 0
            for q in range(2, k + 1):
                inds, vals = [], []
                if q <= k - 1:
                    for v in nbrs:
                        inds.append(y_idx[(u, v, q)]); vals.append(1.0)
                for r in range(-R, 0):
                    inds.append(y_idx[(u, r, q)]); vals.append(1.0)
                for w in nbrs:
                    inds.append(y_idx[(w, u, q - 1)]); vals.append(-1.0)
                add_row(inds, vals, 0.0, 0.0)
            # In-degree <= 1 (implied by sum_{q>=2} out_q <= 1, explicit helps too)
            in_inds = [x_idx[(w, u)] for w in nbrs]
            if len(in_inds) > 1:
                add_row(in_inds, [1.0]*len(in_inds), -highspy.kHighsInf, 1.0)
            # 2-cycle elimination on y: y[u,v,q] + y[v,u,q-1] <= ... already x[u,v]+x[v,u]<=1
    else:
        # Branched CMST: exact flow conservation + cumulative load-packing inequalities!
        for u in range(T):
            nbrs = list(A_T.neighbors(u))
            # Flow conservation: sum_{v,q} q*y[u,v,q] - sum_{w,q} q*y[w,u,q] == 1
            inds, vals = [], []
            for v in nbrs:
                for q in range(1, k):
                    inds.append(y_idx[(u, v, q)]); vals.append(float(q))
            for r in range(-R, 0):
                for q in range(1, k + 1):
                    inds.append(y_idx[(u, r, q)]); vals.append(float(q))
            for w in nbrs:
                for q in range(1, k):
                    inds.append(y_idx[(w, u, q)]); vals.append(-float(q))
            add_row(inds, vals, 1.0, 1.0)
            # Cumulative load-packing cuts: for each p in 1..k-1:
            # sum_w sum_{r>=p} y[w,u,r] <= sum_{q=p+1}^k floor((q-1)/p) * (sum_v y[u,v,q])
            for p in range(1, k):
                inds, vals = [], []
                for w in nbrs:
                    for r in range(p, k):
                        inds.append(y_idx[(w, u, r)]); vals.append(1.0)
                for q in range(p + 1, k + 1):
                    coeff = -float((q - 1) // p)
                    if q <= k - 1:
                        for v in nbrs:
                            inds.append(y_idx[(u, v, q)]); vals.append(coeff)
                    for r in range(-R, 0):
                        inds.append(y_idx[(u, r, q)]); vals.append(coeff)
                add_row(inds, vals, -highspy.kHighsInf, 0.0)
            # Also root-only total flow sum_{t,r,q} q*y[t,r,q] == T (redundant but good)
        # Global load-count valid inequalities:
        # Total number of arcs with load >= p is at most floor(T / p) * ... wait:
        # Even stronger: in any forest of trees on T nodes, the number of nodes with subtree size >= p
        # cannot exceed floor(T / p) ONLY IF they are disjoint! Careful: nested nodes CAN both have subtree size >= p!
        # So DO NOT add invalid global count cuts! Only add provably valid cuts!

    h.addRows(len(rows_lb), np.array(rows_lb), np.array(rows_ub), len(col_inds),
              np.array(row_starts, dtype=np.int32), np.array(col_inds, dtype=np.int32), np.array(col_vals, dtype=np.float64))
    h.run()
    dt = time.time() - t0
    info = h.getInfo()
    status = h.modelStatusToString(h.getModelStatus())
    obj = info.objective_function_value
    bnd = info.mip_dual_bound if not lp_only else obj
    gap = (obj - bnd) / obj * 100.0 if (not lp_only and obj > 0 and bnd < 1e20) else 0.0
    return status, obj, bnd, gap, dt, info.mip_node_count

for rid in [44414, 36981, 36708, 22174, 22171]:
    inst = load_instance("data/optiwindnet-routesets-r26.12-v5.sqlite", rid)
    st_lp, lp_val, _, _, dt_lp, _ = solve_load_indexed(inst, time_limit=30.0, lp_only=True)
    st_m, obj_m, bnd_m, gap_m, dt_m, nodes = solve_load_indexed(inst, time_limit=25.0, lp_only=False)
    c_gap = (inst["cplex_obj"] - inst["cplex_bnd"]) / inst["cplex_obj"] * 100.0
    print(f"id={rid:5d} {inst['name']:16s} {inst['topo']:8s} k={inst['cap']:2d} | CPLEX 6h: obj={inst['cplex_obj']:9.2f} bnd={inst['cplex_bnd']:9.2f} ({c_gap:4.2f}%) | LI-LP={lp_val:9.2f} ({dt_lp:.2f}s) | LI-HiGHS 25s: {st_m:10s} obj={obj_m:9.2f} bnd={bnd_m:9.2f} gap={gap_m:5.2f}% nodes={nodes} ({dt_m:.2f}s)")
