"""Public, paired native tests using only tracked Si/Al basis assets and generated charges."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import numpy as np
from compare_window_outputs import compare, differences

DIRECT = """K_POINTS
5
Direct
0.13 0.07 0.19 1
0.21 0.03 0.29 3
0.31 0.06 0.37 2
0.41 0.08 0.39 5
0.48 0.15 0.42 4
"""
AL_DIRECT = """K_POINTS
5
Direct
0 0 0 1
0.125 0.25 0.375 3
0.5 0 0.5 2
0.5 0.5 0.5 5
0.25 0.5 0.75 4
"""
AL_STRU = """ATOMIC_SPECIES
Al 26.9815385 Al.PD04.PBE.UPF upf201
NUMERICAL_ORBITAL
Al_gga_10au_100Ry_3s3p2d.orb
LATTICE_CONSTANT
7.65
LATTICE_VECTORS
0 0.5 0.5
0.5 0 0.5
0.5 0.5 0
ATOMIC_POSITIONS
Direct
Al
0.0
1
0 0 0 1 1 1
"""
OUTPUT = {
    "out_band": 1, "out_proj_band": 1, "out_dmr": "1 15", "out_dmk": "1 15",
    "out_wfc_lcao": 2, "out_dos": "2 12", "dos_emin_ev": -18, "dos_emax_ev": 24,
    "dos_edelta_ev": 0.1, "dos_sigma": 0.2, "out_ldos": "1 12", "stm_bias": 1.5,
}


def mesh(n):
    return f"K_POINTS\n0\nGamma\n{n} {n} {n} 0 0 0\n"


def rank_process(binary):
    """Called by MPI on each rank; wait4 captures actual solver peak RSS and CPU."""
    child = subprocess.Popen([binary], env=os.environ)
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
    Path(f"rank-{rank}.json").write_text(json.dumps({
        "rank": int(rank), "exit": child.returncode, "peak_rss_KiB": usage.ru_maxrss,
        "user_s": usage.ru_utime, "system_s": usage.ru_stime, "input_blocks": usage.ru_inblock,
        "output_blocks": usage.ru_oublock}) + "\n")
    return child.returncode


def launch(binary, cwd, ranks, mpiexec):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    temporary = cwd / "mpi-tmp"
    temporary.mkdir()
    env.update(TMPDIR=str(temporary), PRTE_MCA_prte_tmpdir_base=str(temporary))
    argv = [mpiexec, "--bind-to", "none", "--oversubscribe", "-n", str(ranks),
            sys.executable, str(Path(__file__).resolve()), "--rank-process", str(binary)]
    start = time.monotonic()
    with (cwd / "console.log").open("w") as log:
        subprocess.run(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = time.monotonic() - start
    receipt = {"wall_s": wall, "ranks": [json.loads(p.read_text()) for p in sorted(cwd.glob("rank-*.json"))]}
    assert len(receipt["ranks"]) == ranks and all(x["exit"] == 0 for x in receipt["ranks"])
    (cwd / "time.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def write_case(cwd, params, stru, kpt):
    cwd.mkdir(parents=True)
    (cwd / "STRU").write_text(stru)
    (cwd / "KPT").write_text(kpt)
    (cwd / "INPUT").write_text("INPUT_PARAMETERS\n" + "\n".join(f"{k} {v}" for k, v in params.items()) + "\n")


def split_charge(scalar_cube, target):
    """Synthetic exact spin split used as a test, not an equilibrium magnetic density."""
    target.mkdir()
    lines = scalar_cube.read_text().splitlines()
    h = 6 + abs(int(lines[2].split()[0]))
    header = lines[:h]
    header[1] = re.sub(r"^\s*1\b", "2", header[1])
    values = np.fromstring(" ".join(lines[h:]), sep=" ")
    for spin, scale in enumerate((0.625, 0.375), 1):
        grid = values * scale
        chunks = [" ".join(f"{x:.16e}" for x in grid[i:i+6]) for i in range(0, len(grid), 6)]
        (target / f"chgs{spin}.cube").write_text("\n".join(header + chunks) + "\n")


def setup(mode, base, sistru, scf_dir, args):
    p = dict(base, calculation="scf", nbands=8, nspin=1, ecutwfc=20, scf_thr="1e-8",
             scf_nmax=100, symmetry=-1, out_chg=1)
    stru, scfk, path = sistru, mesh(2), DIRECT
    if mode == "soc":
        p.update(nspin=4, nbands=16, noncolin=1, lspinorb=1)
        stru = stru.replace("Si_ONCV_PBE-1.0.upf", "Si_ONCV_PBE_FR-1.1.upf")
    elif mode == "metal":
        p.update(nbands=10, ecutwfc=35, scf_thr="1e-7", scf_nmax=60,
                 symmetry=1, smearing_method="fd", smearing_sigma=0.02)
        stru, scfk, path = AL_STRU, mesh(3), AL_DIRECT
    elif mode == "star":
        p.update(symmetry=1)
        path = mesh(4)
    elif mode == "medium":
        # Explicitly replicate the two-atom fixture; cell_replica serves the MD path.
        # This 54-atom cell uses the original public Si basis and 32 Line points.
        p.update(nbands=115)
        prefix, _ = sistru.split("LATTICE_VECTORS", 1)
        points = [
            f"{(i+x)/3:.16g} {(j+x)/3:.16g} {(k+x)/3:.16g} 1 1 1"
            for i in range(3) for j in range(3) for k in range(3) for x in (0.0, 0.25)
        ]
        stru = (prefix + "LATTICE_VECTORS\n0 1.5 1.5\n1.5 0 1.5\n1.5 1.5 0\n"
                + "ATOMIC_POSITIONS\nDirect\nSi\n0.0\n54\n" + "\n".join(points) + "\n")
        scfk = mesh(1)
        path = "K_POINTS\n2\nLine\n0 0 0 31\n0.5 0.5 0 1\n"
    # Independently generate the fixed charge once per material/spinor/symmetry configuration.
    if not scf_dir.exists():
        write_case(scf_dir, p, stru, scfk)
        launch(args.baseline, scf_dir, 1, args.mpiexec)
    if mode == "scalar":
        trial = scf_dir.parent / "scf-candidate-positive-disabled"
        write_case(trial, dict(p, nscf_kbatch=2), stru, scfk)
        launch(args.candidate, trial, 1, args.mpiexec)
        def grid(path):
            rows = path.read_text().splitlines()
            first = 6 + abs(int(rows[2].split()[0]))
            return rows[1:first], np.fromstring(" ".join(rows[first:]), sep=" ")
        left, right = grid(scf_dir / "OUT.baseline/chg.cube"), grid(trial / "OUT.baseline/chg.cube")
        log = (trial / "OUT.baseline/running_scf.log").read_text()
        scf_check = {"converged": "#SCF IS CONVERGED#" in log,
                     "ordinary": "NSCF k window:" not in log,
                     "charge_equal": left[0] == right[0] and np.array_equal(left[1], right[1])}
        (trial / "scf-comparison.json").write_text(json.dumps(scf_check) + "\n")
        assert all(scf_check.values()), scf_check
    p.pop("out_chg"); p.pop("scf_nmax")
    p.update(OUTPUT, calculation="nscf", init_chg="file", read_file_dir=str(scf_dir / "OUT.baseline"),
             smearing_method="fd", smearing_sigma=0.05)
    if mode == "soc":
        p.update(nbands=13, nb2d=3, out_app_flag=2)
    elif mode in ("dual", "gamma"):
        charge = scf_dir.parent / "split-charge"
        if not charge.exists():
            split_charge(scf_dir / "OUT.baseline" / "chg.cube", charge)
        p.update(nspin=2, nupdown=2.0, nb2d=2, read_file_dir=str(charge))
        if mode == "gamma":
            p.update(gamma_only=1)
            path = mesh(1)
    elif mode in ("ocp", "fixed"):
        p.update(smearing_method="fixed", smearing_sigma=0)
        if mode == "ocp":
            values = []
            for i, weight in enumerate((1, 3, 2, 5, 4)):
                occupied = [0, 1, 2, 4] if i == 0 else [0, 1, 2, 3]
                values += [2 * weight / 15 if band in occupied else 0 for band in range(8)]
            p.update(ocp=1, ocp_set=" ".join(format(x, ".17g") for x in values), stm_bias="-10 10 3")
    elif mode == "kpool":
        p.update(kpar=2, nb2d=2)
    elif mode == "mulliken":
        p.update(out_mul=1)
    if mode in ("gamma", "kpool", "medium"):
        # The existing fallback tests intentionally request band/projection output only.
        for key in OUTPUT:
            if key not in ("out_band", "out_proj_band"):
                p.pop(key, None)
    return p, stru, path


def run_suite(args):
    args.workdir.mkdir(parents=True, exist_ok=False)
    base = {
        "suffix": "baseline", "basis_type": "lcao", "ks_solver": "scalapack_gvx",
        "gamma_only": 0, "pseudo_dir": str(args.repo / "tests/PP_ORB"),
        "orbital_dir": str(args.repo / "tests/PP_ORB")
    }
    sistru = (args.repo / "tests/tests_basic_nao_multik/nscf_out_band_pband/STRU").read_text()
    reports = []
    failed = False
    for mode in args.cases:
        work = args.workdir / mode
        work.mkdir()
        charge_key = mode if mode in ("soc", "metal", "star", "medium") else "scalar"
        p, stru, kpt = setup(mode, base, sistru, args.workdir / ("scf-" + charge_key), args)
        for nrank in args.ranks:
            # kpar=2 is an existing valid multi-pool case, meaningful with at least 2 ranks.
            if mode == "kpool" and nrank < 2:
                continue
            db = work / f"np{nrank}"
            db.mkdir()
            timing = {"upstream": [], "default": [], "window2": []}
            modes = ("upstream", "default", "window2")
            for repeat in range(args.repeats):
                d = db / f"repeat-{repeat+1}"
                d.mkdir()
                order = modes[repeat % 3:] + modes[:repeat % 3]
                for run in order:
                    q = dict(p)
                    if run == "window2":
                        q["nscf_kbatch"] = 2 if mode not in ("gamma", "kpool") else 1
                    target = d / run
                    write_case(target, q, stru, kpt)
                    binary = args.baseline if run == "upstream" else args.candidate
                    receipt = launch(binary, target, nrank, args.mpiexec)
                    timing[run].append(receipt)
                for run in ("default", "window2"):
                    result = compare(d / "upstream", d / run)
                    result["differences"] = differences(result)
                    log = (d / run / "OUT.baseline/running_nscf.log").read_text()
                    result["window_receipts"] = re.findall(r"NSCF k window:[^\n]+", log)
                    if run == "window2":
                        activated = any(re.search(r"\d+ of \d+", line) for line in result["window_receipts"])
                        expected = mode not in ("gamma", "kpool", "mulliken")
                        if activated != expected:
                            result["differences"].append("unexpected window/fallback route")
                    failed |= bool(result["differences"])
                    (d / f"{run}-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
            summaries = {route: {
                "all_wall_s": [x["wall_s"] for x in rows],
                "median_wall_s": statistics.median(x["wall_s"] for x in rows),
                "max_rank_HWM_KiB": max(r["peak_rss_KiB"] for x in rows for r in x["ranks"])}
                for route, rows in timing.items()}
            reports.append({"case": mode, "ranks": nrank, "timing": summaries})
    (args.workdir / "summary.json").write_text(json.dumps({"differences_found": failed, "cases": reports}, indent=2) + "\n")
    return int(failed)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--rank-process":
        raise SystemExit(rank_process(sys.argv[2]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--candidate", required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--repo", required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--workdir", required=True, type=lambda x: Path(x).resolve())
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", default=1, type=int)
    parser.add_argument("--cases", nargs="+", default=["scalar", "soc", "metal", "star", "dual", "ocp", "fixed", "gamma", "kpool", "mulliken"],
                        choices=["scalar", "soc", "metal", "star", "dual", "ocp", "fixed", "gamma", "kpool", "mulliken", "medium"])
    raise SystemExit(run_suite(parser.parse_args()))
