import csv
import os
import re
import subprocess
import sys
from pathlib import Path

TH = 30
REPEATS = 5
RUNS = 3
TIMEOUT = 600
ROOT = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
DATASETS = ["small_50", "small_100", "medium_50", "medium_100", "large_50", "large_100", "xlarge_50", "xlarge_100", "odd_50"]
THREADS = [1, 2, 4, 8, 16, 20]
PROCS = [1, 2, 4, 8]
SCHEDULES = ["static", "dynamic,256"]
if QUICK:
    DATASETS = ["small_50"]
    THREADS = [1, 2]
    PROCS = [1, 2]
    RUNS = 1
OUT = Path(__file__).parent / "results" / ("quick" if QUICK else "full")
FOLDER = {"seq": "BG_Sequential", "omp": "BG_OpenMP", "mpi": "BG_MPI"}
MPI_LINE = re.compile(r"\[MPI TIME\] run (\d+)\s+p=(\d+)\s+total ([\d.]+) ms\s+compute ([\d.]+) ms\s+communication ([\d.]+) ms")


def run(version, dataset, workers, schedule):
    env = dict(os.environ)
    env.pop("OMP_SCHEDULE", None)
    if schedule != "-":
        env["OMP_SCHEDULE"] = schedule
    exe = str(ROOT / "x64" / "Release" / f"{FOLDER[version]}.exe")
    args = [exe, f"..\\Data\\Input\\{dataset}", str(TH), str(workers), "none", str(REPEATS)]
    if version == "mpi":
        args = ["mpiexec", "-n", str(workers)] + args
    try:
        p = subprocess.run(args, cwd=ROOT / FOLDER[version], capture_output=True, text=True, timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {TIMEOUT} s"
    except FileNotFoundError:
        return None, f"program not found: {args[0]}"
    if p.returncode != 0:
        return None, f"exit code {p.returncode}: {(p.stderr or p.stdout).strip()[-200:]}"
    return p.stdout.splitlines(), None


def parse(lines, workers):
    result = next((l for l in lines if l.startswith("RESULT,")), None)
    if result is None:
        return None, "no RESULT line"
    r = result.split(",")
    if len(r) != 10:
        return None, f"malformed RESULT line: {result}"
    try:
        if int(r[6]) != workers:
            return None, f"RESULT says {r[6]} workers, expected {workers}"
        float(r[8])
        float(r[9])
    except ValueError:
        return None, f"malformed RESULT line: {result}"
    return r, None


jobs = []
for ds in DATASETS:
    jobs.append(("seq", ds, 1, "-"))
    jobs += [("omp", ds, n, s) for s in SCHEDULES for n in THREADS]
    jobs += [("mpi", ds, n, "-") for n in PROCS]

raw, mpi, failures = [], [], []
total = len(jobs) * RUNS
i = 0

for version, ds, n, schedule in jobs:
    for run_no in range(1, RUNS + 1):
        i += 1
        lines, error = run(version, ds, n, schedule)
        if error is None:
            r, error = parse(lines, n)
        if error:
            print(f"[{i}/{total}] FAILED  {version} {ds} n={n} {schedule}: {error}")
            failures.append([version, schedule, ds, n, run_no, error])
            continue

        raw.append([r[1], schedule] + r[2:10] + [run_no])
        print(f"[{i}/{total}] {version} {schedule} {ds} n={n} run {run_no} -> best {r[9]} ms")
        for l in lines:
            m = MPI_LINE.search(l)
            if m:
                mpi.append([ds, m.group(2), m.group(3), m.group(4), m.group(5), run_no, m.group(1)])

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "raw_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "schedule", "dataset", "width", "height", "frames", "workers", "TH", "avg_ms", "best_ms", "run"])
    w.writerows(raw)
with open(OUT / "mpi_breakdown.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "processes", "total_ms", "compute_ms", "communication_ms", "run", "repeat"])
    w.writerows(mpi)
with open(OUT / "failures.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "schedule", "dataset", "workers", "run", "error"])
    w.writerows(failures)

print(f"\nSaved {len(raw)} results, {len(failures)} failures to {OUT}")