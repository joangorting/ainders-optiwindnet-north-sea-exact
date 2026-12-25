# Closing Open Offshore Wind Cable-Routing Benchmarks via Polyhedral Load-Indexed Cut-and-Branch and Exact Rational Dual Certification (`v1.0.0`)

**Author:** Anders Houlberg (`ORCID: 0009-0001-5943-3957`, Ainders Math Lab, Copenhagen)  
**License:** MIT (code, benchmark logs, and exact rational certificates); companion manuscript CC BY 4.0  
**Target Benchmark:** DTU Wind Energy [`OptiWindNet RouteSets`](https://doi.org/10.5281/zenodo.25504573) release `26.12-v5` (CC-BY-4.0) & [`DTUWindEnergy/OptiWindNet`](https://github.com/DTUWindEnergy/OptiWindNet) commit `664de8708aa35936137cd64327787dbd9460e82d`

---

## Headline Verified Results

- **67-Instance Purposive Suite (24 Built/Planned Offshore Wind Farms, 100% Cold-Start 4-Thread HiGHS 1.16.1):**
  - **30/67 previously open non-augmented instances closed to `0.00%` proven optimality** under each instance's exact database feeder limit across **14 European wind farms** (26 unmodified-site, 4 `.1_OSS` variants; 28 radial under `max_feeders = "min+1"`, 2 branched unbounded `F_max = inf`).
  - **10/10 same-row open Danish instances closed (`100%`):** *Horns Rev 1* (`5/5`), *Rødsand 2* (`1/1`), *Anholt* (`4/4`).
  - **Cross-topology robustness:** `27/30` overall and `8/10` Danish closures remain strictly `> 0.5%` open even against cross-topology branched CPLEX bounds.
  - **52/67 beat the best published exact dual bound** (3–6 h warmstarted CPLEX 22.1.1 / 1 h Gurobi 12.0), reducing combined gaps by `51.3%`–`80.8%` on 12 still-open instances.
  - **Cumulative cross-hardware wall-clock ratios on the 30 closures:** `86×`–`2,885×` (median `390×`, geometric mean `398×`).
- **Controlled Same-Hardware Benchmark (10 Flagship Instances, Apple M4 Max, 4 Threads, Cold-Start HiGHS 1.16.1, 120 s SCF Limit):**
  - Verified standalone SCF re-implementation (`src/verify_scf_match.py`, matching native `OptiWindNet` root LP on `10/10` to max difference `1.254e-08 m`): closes **`0/10`** (`1.35%`–`6.72%` gaps).
  - Our polyhedral formulation: closes **`9/10`** in `7.1 s`–`96.8 s`, and **1-thread L5 root LP (`0.94 s`–`5.31 s`, 0 B&B nodes) beats both same-row and cross-topology branched 3–6 h CPLEX dual bounds on `10/10`**.
- **7 Tier-1 Solver-Free Exact Rational Neumaier–Shcherbina Certificates (`certs/cert_*.json`):**
  - Independently verified by the standalone stdlib-only verifier (`python3 -O src/verify_certificate.py`, zero solver/`OptiWindNet`/NumPy imports) across **243 dual leaves** (88,233 reconstructed LP rows, 0 Farkas leaves; 5/7 live-exercising 98 RCIs + 219 extended cuts) to gap `UB - LB ∈ [7.93e-11, 4.94e-8] m` (honestly labeled `certified_bound_tol_1e-4m`).
  - Passed **35/35 adversarial verifier security checks** (`python3 -O src/test_verifier_security.py`) and **7/7 bit-for-bit direct SQLite DB-binding checks** (`src/verify_certs_against_db.py`).
- **Post-Detour Physical Geometry (`OptiWindNet` `PathFinder` + `validate_routeset`):**
  - **32/32** closed or improved-objective solutions validated with **`0` errors** and zero exact straight-segment crossings across all 67 archived solutions.
  - **7 crossing-free physical networks strictly shorter than every same-topology database entry** (up to `-1,290.34 m` on *Seagreen*; 2—*Belwind* `k=8` and *Race Bank.1_OSS* `k=6`—beating every solver and both topologies).

### Honest Scope & Limitations
- **Feeder-Count Constraints:** All 28 closed radial instances enforce the database constraint `max_feeders = "min+1"`; `20/28` are already pruned at the root for `F >= F_min + 2`, while `8` (`36527, 32580, 36981, 34351, 35348, 35900, 33251, 45785`) are marked `NOT_PRUNED_BY_BASE_LP` in `fmin2_pruning_check.json`.
- **Post-Detour Increases:** `4` of the 30 closed solutions (`105, 32580, 45865, 45866`) yield longer post-detour physical lengths than CPLEX's stored solution (documented case-by-case in Section 3.3 of the paper).
- **Scaling Limits:** Across the 67 cold-start runs, our primal is strictly better on `8/67`, equal on `29/67`, and worse on `30/67`; our dual bound trails the best published exact bound on `15/67` (10 branched `k >= 7, T >= 80` instances and 5 radial `k >= 9` instances, where Branch-Cut-and-Price is needed).

---

## Repository Contents

- `paper/dk9_optiwindnet.pdf` & `paper/dk9_optiwindnet.tex` (+ `fig1_layouts.pdf`, `fig2_ablation.pdf`, `fig3_gap_speedup.pdf`): 13-page companion manuscript, deterministic `Tectonic 0.17.0` (`TZ=UTC SOURCE_DATE_EPOCH=1700000000 -Z deterministic-mode`, `2/2` bit-exact SHA-256 `a4763120fcd57b09237204d2985eb130ec370c4092ec5df3cb5f640761382022`).
- `certs/cert_{105,128,34351,44414,44774,45865,45876}.json`: 7 Tier-1 exact rational Neumaier–Shcherbina B&B certificates.
- `src/`: Complete solver, standalone stdlib rational verifier, certificate generator, DB-binding verifier, SCF equivalence verifier, adversarial security tests, and paper/figure generation scripts (all untouched from audited RC1).
  - `src/polyhedral_solver.py`: Load-indexed Cut-and-Branch solver, feeder-count disjunction, radial 2-cycle & branched superadditive/dominance cuts, RCI/extended cut separation.
  - `src/verifier.py`: Exact rational primal feasibility & root-dual helper.
  - `src/certify.py`: Exact rational Neumaier–Shcherbina B&B certificate generator.
  - `src/verify_certificate.py`: Standalone stdlib-only exact rational certificate verifier (zero solver/`OptiWindNet`/NumPy imports, directed outward rounding, strict RFC 8259 JSON checks).
  - `src/test_verifier_security.py`: 35-check adversarial verifier security test suite.
  - `src/verify_certs_against_db.py`, `src/test_rci_ext_active_cert.py`, `src/verify_scf_match.py`, `src/check_fmin2_pruning.py`: Independent verification and audit scripts.
  - `src/pilot_lp_mip.py`, `src/run_step1_pilot.py`, `step1_pilot_results.json`: Archived early-development pilot artifacts (recorded prior to removing warmstarts via `ws_arcs = None` in the shipped cold-start `src/polyhedral_solver.py`; not part of the reproducible cold-start benchmark pipeline).
- Frozen benchmark logs (all 9 logs + 7 certificates = 16 files verified by `MANIFEST.sha256`):
  `phaseA_results.jsonl`, `phaseB_results.jsonl`, `merged_summary.json`, `ablation_results.json`, `controlled_scf_baseline.json`, `detour_and_db_check.json`, `scf_match_log.json`, `fmin2_pruning_check.json`, `certs_summary.json`.
- `MANIFEST.sha256` & `requirements.txt`: Frozen artifact digests and pinned Python environment.

---

## Fast Zero-Dependency Verification (No MIP Solver or External Data Needed)

Using only standard-library Python 3 (no `pip install`, no HiGHS, no SQLite database required):

```bash
# 1. Verify all 16 frozen benchmark logs and Tier-1 certificates
shasum -a 256 -c MANIFEST.sha256

# 2. Verify all 7 Tier-1 exact rational Neumaier-Shcherbina B&B certificates (under -O)
python3 -O src/verify_certificate.py certs/cert_*.json

# 3. Run all 35 adversarial verifier security checks (under -O)
python3 -O src/test_verifier_security.py
```

---

## Upstream DTU Wind Energy Inputs (For DB-Binding & Full Benchmark Replay)

Third-party DTU Wind Energy assets are **not** redistributed in this repository. To run the direct SQLite DB-binding check, `OptiWindNet` `PathFinder` checks, or full benchmark regeneration:

1. **Fetch `DTUWindEnergy/OptiWindNet` at the exact reference commit:**
   ```bash
   git clone https://github.com/DTUWindEnergy/OptiWindNet.git OptiWindNet
   git -C OptiWindNet checkout 664de8708aa35936137cd64327787dbd9460e82d
   ```
2. **Download `OptiWindNet RouteSets` release `26.12-v5` (CC-BY-4.0):**
   - Zenodo DOI: `10.5281/zenodo.25504573`
   - Decompress to `data/optiwindnet-routesets-r26.12-v5.sqlite` and verify MD5:
     ```bash
     md5 data/optiwindnet-routesets-r26.12-v5.sqlite
     # Expected: 780e1dc9df1d57b6641d5d04afe2f4ed
     ```
3. **Create the pinned Python environment (`requirements.txt`):**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/pip install -e OptiWindNet --no-deps
   ```

### Independent DB-Binding & Solver-Backed Verification Commands

```bash
# Direct SQLite bit-for-bit DB binding for all 7 certificates (zero polyhedral_solver import)
.venv/bin/python3 src/verify_certs_against_db.py certs/cert_*.json

# Active positive-multiplier RCI/Ext cut replay & live HiGHS Farkas ray unit test
.venv/bin/python3 src/test_rci_ext_active_cert.py

# Standalone SCF vs. native OptiWindNet root-LP equivalence check (read-only by default)
.venv/bin/python3 src/verify_scf_match.py

# Feeder-count F >= F_min + 2 root-LP pruning audit (read-only by default)
.venv/bin/python3 src/check_fmin2_pruning.py
```

### Full End-to-End Cold-Start Regeneration Pipeline (Ordered)

```bash
.venv/bin/python3 src/run_phaseA_suite.py --overwrite
.venv/bin/python3 src/run_phaseB_polish.py --overwrite
.venv/bin/python3 src/merge_and_plot.py
.venv/bin/python3 src/run_ablation_and_certs.py
.venv/bin/python3 src/run_controlled_scf.py
.venv/bin/python3 src/verify_scf_match.py --write
.venv/bin/python3 src/finish_certs_and_tests.py
.venv/bin/python3 src/run_r2_evidence.py
.venv/bin/python3 src/check_fmin2_pruning.py --write
.venv/bin/python3 src/build_paper.py --allow-fresh
cd paper && TZ=UTC SOURCE_DATE_EPOCH=1700000000 tectonic -Z deterministic-mode dk9_optiwindnet.tex
```

*Note on Frozen Logs vs. Fresh Regeneration:* The archived Phase A+B MIP logs (`phaseA_results.jsonl`, `phaseB_results.jsonl`, `merged_summary.json`) were recorded prior to removing a factor-of-2 scaling bug in heuristic contracted-graph weights inside `separate_cuts` (which only missed valid cuts without affecting feasibility or optima), whereas the shipped `src/polyhedral_solver.py`, `ablation_results.json`, `certs/cert_*.json`, and `src/test_rci_ext_active_cert.py` all use the fixed separator. Re-running the time-limited 4-thread MIP runs from scratch therefore uses the stronger separator and reflects multi-threaded scheduling variance.

## AI-Assisted Research & Verification Disclosure

This work was conducted by **Anders Houlberg** (Research Lead, Ainders Math Lab, Copenhagen, Denmark) using Ainders Math Lab's AI-assisted mathematical research and formal-verification workflow, covering literature analysis, search-heuristic engineering, formalization, code synthesis, and independent multi-model adversarial review. Every mathematical claim and certificate in this repository is independently machine-checked by formal proof kernels and/or deterministic external verifiers, and the human author takes full responsibility for the release.
