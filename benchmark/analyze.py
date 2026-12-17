import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODE = "quick" if "--quick" in sys.argv else "full"
here = Path(__file__).parent
results = here / "results" / MODE
charts = here / "charts" / MODE
charts.mkdir(parents=True, exist_ok=True)


def save(name):
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(charts / name, dpi=150, bbox_inches="tight")
    plt.close()


raw = pd.read_csv(results / "raw_results.csv")
best = raw.groupby(["version", "schedule", "dataset", "width", "height", "frames", "workers"], as_index=False)["best_ms"].min()
seq = best[best.version == "seq"].set_index("dataset")["best_ms"]
best["speedup"] = best.dataset.map(seq) / best.best_ms
best["efficiency"] = best.speedup / best.workers
best["size"] = best.width * best.height * best.frames
best = best.sort_values(["size", "version", "schedule", "workers"])
order = list(best.dataset.unique())
biggest = order[-1]

omp_all = best[best.version == "omp"]
main_schedule = omp_all.groupby("schedule").best_ms.sum().idxmin()
omp = omp_all[omp_all.schedule == main_schedule]
mpi = best[best.version == "mpi"]
print(f"OpenMP schedule used in the main charts (fastest overall): {main_schedule}\n")

best.drop(columns="size").to_csv(results / "summary.csv", index=False, float_format="%.3f")
print(best.drop(columns="size").to_string(index=False))

for name, d, xlabel in [("omp", omp, f"threads ({main_schedule})"), ("mpi", mpi, "processes")]:
    for metric in ["speedup", "efficiency"]:
        plt.figure(figsize=(8, 5))
        for ds in order:
            x = d[d.dataset == ds]
            plt.plot(x.workers, x[metric], marker="o", label=ds)
        workers = sorted(d.workers.unique())
        if metric == "speedup":
            plt.plot(workers, workers, "k--", label="ideal")
        else:
            plt.axhline(1, color="k", linestyle="--", label="ideal")
        plt.xlabel(xlabel)
        plt.ylabel(metric)
        plt.title(f"{name.upper()} {metric} vs sequential")
        save(f"{metric}_{name}.png")

plt.figure(figsize=(8, 5))
for label, d in [("OpenMP " + main_schedule, omp), ("MPI", mpi)]:
    x = d[d.dataset == biggest]
    plt.plot(x.workers, x.speedup, marker="o", label=label)
workers = sorted(set(omp.workers) | set(mpi.workers))
plt.plot(workers, workers, "k--", label="ideal")
plt.xlabel("threads / processes")
plt.ylabel("speedup")
plt.title(f"OpenMP vs MPI speedup ({biggest})")
save("omp_vs_mpi_speedup.png")

plt.figure(figsize=(8, 5))
for schedule in sorted(omp_all.schedule.unique()):
    x = omp_all[(omp_all.schedule == schedule) & (omp_all.dataset == biggest)]
    plt.plot(x.workers, x.best_ms, marker="o", label=f"OpenMP {schedule}")
x = mpi[mpi.dataset == biggest]
plt.plot(x.workers, x.best_ms, marker="s", label="MPI")
plt.axhline(seq[biggest], color="k", linestyle="--", label="sequential")
plt.xlabel("threads / processes")
plt.ylabel("best time in ms")
plt.title(f"Execution time vs workers ({biggest})")
save("time_vs_workers.png")

max_threads = omp_all.workers.max()
sched = omp_all[omp_all.workers == max_threads].pivot(index="dataset", columns="schedule", values="best_ms").reindex(order)
sched.plot.bar(figsize=(10, 5))
plt.ylabel("best time in ms")
plt.title(f"OpenMP static vs dynamic scheduling ({max_threads} threads)")
save("schedule_compare.png")

common = sorted(set(omp.workers) & set(mpi.workers))
fixed = 8 if 8 in common else common[-1]
plt.figure(figsize=(10, 5))
plt.plot(order, [seq[ds] for ds in order], marker="o", label="sequential")
for label, d in [(f"OpenMP {main_schedule}", omp), ("MPI", mpi)]:
    x = d[d.workers == fixed].set_index("dataset").reindex(order)
    plt.plot(order, x.best_ms, marker="o", label=label)
plt.yscale("log")
plt.xticks(rotation=30)
plt.ylabel("best time in ms (log scale)")
plt.title(f"Scaling with input size ({fixed} threads / processes)")
save("scaling_fixed_workers.png")

times = pd.DataFrame(
    {v: [best[(best.version == v) & (best.dataset == ds)].best_ms.min() for ds in order] for v in ["seq", "omp", "mpi"]},
    index=order,
)
times.plot.bar(figsize=(10, 5), logy=True)
plt.ylabel("best time in ms (log scale)")
plt.title("Fastest configuration of each version per dataset")
save("time_per_dataset.png")

m = pd.read_csv(results / "mpi_breakdown.csv")
if not m.empty:
    m = m.groupby(["dataset", "processes"], as_index=False)[["compute_ms", "communication_ms"]].mean()
    ds = [d for d in order if d in set(m.dataset)][-1]
    m = m[m.dataset == ds].set_index("processes")[["compute_ms", "communication_ms"]]
    m.plot.bar(stacked=True, figsize=(7, 5))
    plt.ylabel("time in ms (mean of the timed repeats)")
    plt.title(f"MPI compute vs communication ({ds})")
    save("mpi_breakdown.png")
else:
    print("\nNo MPI timing lines found, skipped mpi_breakdown.png")

print(f"\nSaved summary.csv to {results} and charts to {charts}")