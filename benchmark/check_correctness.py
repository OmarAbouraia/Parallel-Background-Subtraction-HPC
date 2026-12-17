import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TH = 30
TIMEOUT = 300
ROOT = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
KEEP = "--keep-outputs" in sys.argv
DATASETS = [f"{size}_{frames}" for size in ["small", "medium", "large", "xlarge", "odd"] for frames in [10, 50, 100]]
if QUICK:
    DATASETS = ["small_10", "odd_50"]
CASES = [("omp", n, s) for s in ["static", "dynamic,256"] for n in [1, 2, 4, 8, 16, 20]]
CASES += [("mpi", n, "-") for n in [1, 2, 3, 4, 8]]
FOLDER = {"seq": "BG_Sequential", "omp": "BG_OpenMP", "mpi": "BG_MPI"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def expected_names(dataset):
    frames = [f for f in (ROOT / "Data" / "Input" / dataset).iterdir() if f.suffix.lower() in IMAGE_EXT]
    return ["background.png"] + [f"mask_{i:04d}.png" for i in range(1, len(frames) + 1)]


def run(version, dataset, workers, out_dir, schedule="-"):
    try:
        if out_dir.exists():
            shutil.rmtree(out_dir)
    except OSError as e:
        return f"could not delete old output: {e}"

    env = dict(os.environ)
    env.pop("OMP_SCHEDULE", None)
    if schedule != "-":
        env["OMP_SCHEDULE"] = schedule

    exe = str(ROOT / "x64" / "Release" / f"{FOLDER[version]}.exe")
    args = [exe, f"..\\Data\\Input\\{dataset}", str(TH), str(workers), str(out_dir), "1"]
    if version == "mpi":
        args = ["mpiexec", "-n", str(workers)] + args
    try:
        p = subprocess.run(args, cwd=ROOT / FOLDER[version], capture_output=True, text=True, timeout=TIMEOUT, env=env)
    except subprocess.TimeoutExpired:
        return f"timed out after {TIMEOUT} s"
    except FileNotFoundError:
        return f"program not found: {args[0]}"
    if p.returncode != 0:
        return f"exit code {p.returncode}: {(p.stderr or p.stdout).strip()[-300:]}"
    return None


def check_files(folder, expected, label=""):
    names = {f.name for f in folder.glob("*.png")}
    problems = [f"{label}missing {n}" for n in expected if n not in names]
    problems += [f"{label}extra {n}" for n in sorted(names) if n not in expected]
    return problems


def load(path):
    with Image.open(path) as im:
        return np.array(im)


def compare(ref_dir, out_dir, expected):
    problems = check_files(ref_dir, expected, "reference ") + check_files(out_dir, expected)
    compared = 0
    diff_pixels = 0
    for f in expected:
        if not (ref_dir / f).exists() or not (out_dir / f).exists():
            continue
        try:
            a = load(ref_dir / f)
            b = load(out_dir / f)
        except OSError:
            problems.append(f"{f}: unreadable image")
            continue
        compared += 1
        if a.shape != b.shape:
            problems.append(f"{f}: different size")
            continue
        wrong = a != b
        if wrong.ndim == 3:
            wrong = wrong.any(axis=2)
        count = int(wrong.sum())
        if count > 0:
            diff_pixels += count
            problems.append(f"{f}: {count} pixels differ")
    if compared == 0:
        problems.append("no images compared")
    return problems, compared, diff_pixels


results = []


def record(ds, version, workers, schedule, reference, status, problems, compared, diff_pixels):
    print(f"{status:<7} {ds:<10} {version} {workers:<2} {schedule:<11} vs {reference:<10} {'; '.join(problems)[:150]}")
    results.append([ds, version, workers, schedule, TH, reference, compared, diff_pixels, status, "; ".join(problems)])


for ds in DATASETS:
    expected = expected_names(ds)
    seq_dir = ROOT / "Data" / "OutPut" / f"check_{ds}_seq1"
    mi_ref = ROOT / "Data" / "Reference" / ds

    error = run("seq", ds, 1, seq_dir)
    if error:
        problems, compared, diff, reference = [error], 0, 0, "-"
    elif mi_ref.exists():
        (problems, compared, diff), reference = compare(mi_ref, seq_dir, expected), "Mi_ref"
    else:
        problems, compared, diff, reference = check_files(seq_dir, expected), len(expected), 0, "file list"

    if problems:
        record(ds, "seq", 1, "-", reference, "FAIL", problems, compared, diff)
        for version, workers, schedule in CASES:
            record(ds, version, workers, schedule, "seq", "SKIPPED", ["sequential reference failed"], 0, 0)
        continue
    record(ds, "seq", 1, "-", reference, "PASS", [], compared, diff)

    for version, workers, schedule in CASES:
        name = f"check_{ds}_{version}{workers}" + ("" if schedule == "-" else "_" + schedule.split(",")[0])
        out_dir = ROOT / "Data" / "OutPut" / name
        error = run(version, ds, workers, out_dir, schedule)
        if error:
            record(ds, version, workers, schedule, "seq", "FAIL", [error], 0, 0)
            continue
        problems, compared, diff = compare(seq_dir, out_dir, expected)
        record(ds, version, workers, schedule, "seq", "FAIL" if problems else "PASS", problems, compared, diff)
        if not problems and not KEEP:
            shutil.rmtree(out_dir, ignore_errors=True)

(Path(__file__).parent / "results").mkdir(exist_ok=True)
with open(Path(__file__).parent / "results" / "correctness.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "version", "workers", "schedule", "TH", "compared_to", "images_compared", "diff_pixels", "status", "problems"])
    w.writerows(results)

counts = {s: sum(1 for r in results if r[8] == s) for s in ["PASS", "FAIL", "SKIPPED"]}
print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIPPED']} skipped")