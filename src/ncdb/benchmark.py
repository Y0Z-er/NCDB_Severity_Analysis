"""Member 2: fresh-process, equivalent Spark and Pandas benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time
import psutil
from .config import ROOT, PARQUET, YEARS, SPARK_THREADS, SPARK_MEMORY, parquet_paths

COLS = ["C_YEAR", "C_HOUR", "C_SEV", "P_USER"]

def rss_tree():
    """Summed resident memory, incl. Spark JVM; shared pages may be counted twice."""
    me = psutil.Process()
    total = 0
    for proc in [me, *me.children(recursive=True)]:
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 2**20

def pandas_operation(paths):
    import pandas as pd
    import pyarrow as pa
    pa.set_cpu_count(SPARK_THREADS)
    pa.set_io_thread_count(SPARK_THREADS)
    raw = pd.read_parquet(paths, columns=COLS, engine="pyarrow")
    for c in COLS:
        raw[c] = raw[c].astype("string").str.strip().str.upper()
    keep = (raw.C_YEAR.str.fullmatch(r"[0-9]{4}", na=False)
            & raw.C_HOUR.str.fullmatch(r"[0-9]{1,2}", na=False)
            & raw.C_SEV.isin(["1", "2"]) & (raw.P_USER == "1"))
    df = raw.loc[keep, ["C_YEAR","C_HOUR","C_SEV"]].copy()
    df["year"] = df.C_YEAR.astype(int)
    df["hour"] = df.C_HOUR.astype(int)
    df = df.loc[df.hour.between(0, 23)]
    df["fatal"] = (df.C_SEV == "1").astype(int)
    grouped = df.groupby(["year", "hour"]).fatal.agg(["size","sum"]).reset_index()
    return [tuple(map(int, row)) for row in grouped.itertuples(index=False, name=None)]

def spark_operation(spark, paths):
    from pyspark.sql import functions as F
    posix_paths = [Path(p).resolve().as_posix() for p in paths]
    raw = spark.read.parquet(*posix_paths).select(*[F.upper(F.trim(F.col(c))).alias(c) for c in COLS])
    groups = (raw.where(F.col("C_YEAR").rlike("^[0-9]{4}$")
                       & F.col("C_HOUR").rlike("^[0-9]{1,2}$")
                       & F.col("C_SEV").isin("1", "2") & (F.col("P_USER") == "1"))
              .withColumn("year", F.expr("try_cast(C_YEAR as int)"))
              .withColumn("hour", F.expr("try_cast(C_HOUR as int)"))
              .where(F.col("hour").between(0, 23))
              .withColumn("fatal", (F.col("C_SEV") == "1").cast("int"))
              .groupBy("year", "hour")
              .agg(F.count("*").alias("size"), F.sum("fatal").alias("sum"))
              .orderBy("year", "hour").collect())
    return [tuple(map(int, r)) for r in groups]

def worker(engine, paths, result_path):
    spark = None
    if engine == "spark":
        from .config import spark_session
        spark = spark_session("Benchmark")
        spark.range(1).count()  # initialize JVM/execution outside measured interval
    else:
        import pandas
        import pyarrow
    baseline = rss_tree()
    peak = [baseline]
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_tree())
            stop.wait(.05)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        rows = spark_operation(spark, paths) if spark else pandas_operation(paths)
        elapsed = time.perf_counter() - start
        peak[0] = max(peak[0], rss_tree())
        rows = sorted(rows)
        result = {"runtime_s": elapsed, "baseline_rss_mib": baseline,
                  "peak_rss_mib": peak[0], "incremental_peak_mib": max(0, peak[0]-baseline),
                  "driver_rows": sum(r[2] for r in rows), "fatal_driver_rows": sum(r[3] for r in rows),
                  "groups": len(rows),
                  "checksum": hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
        Path(result_path).write_text(json.dumps(result), encoding="utf-8")
    finally:
        stop.set()
        thread.join()
        if spark:
            spark.stop()

def run_trial(engine, paths, timeout=1800):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest = Path(tmp) / "result.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        env["PYSPARK_PYTHON"] = sys.executable
        env["PYSPARK_DRIVER_PYTHON"] = sys.executable
        if engine == "spark":
            env["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {SPARK_MEMORY} pyspark-shell"
        posix_paths = [Path(p).resolve().as_posix() for p in paths]
        cmd = [sys.executable, "-m", "ncdb.benchmark", "--worker", engine, "--result", str(dest), *posix_paths]
        with (Path(tmp) / "worker.log").open("w+", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, cwd=ROOT)
            try:
                code = proc.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    for child in psutil.Process(proc.pid).children(recursive=True):
                        child.kill()
                except psutil.Error:
                    pass
                proc.kill()
                proc.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                return {"status": "timeout", "error": str(exc)}
            if code or not dest.exists():
                log.seek(0)
                return {"status": "failed", "error": f"Exit {code}: {log.read()[-1500:]}"}
        return {"status": "ok", **json.loads(dest.read_text(encoding="utf-8"))}

def benchmark(out, repeats=3, sizes=(1,5,10,21), years=YEARS, directory=PARQUET, timeout=1800):
    import pandas as pd
    import pyarrow.parquet as pq
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    all_paths = parquet_paths(years, directory)
    metadata = {"platform": platform.platform(), "python": sys.version,
                "logical_cpus": os.cpu_count(), "ram_gib": psutil.virtual_memory().total/2**30,
                "spark_threads": SPARK_THREADS, "spark_driver_memory": SPARK_MEMORY,
                "pandas": pd.__version__, "repeats": repeats,
                "years": list(years), "sizes": list(sizes)}
    for lib in ("pyspark", "pyarrow"):
        from importlib.metadata import version
        metadata[lib] = version(lib)
    (out/"environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    records = []
    for size in sizes:
        if not 1 <= size <= len(all_paths):
            raise ValueError(f"Invalid benchmark size {size}")
        paths = all_paths[:size]
        input_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
        for trial in range(1, repeats+1):
            order = ("pandas","spark") if trial % 2 else ("spark","pandas")
            for engine in order:
                print(f"Years={size}, trial={trial}, engine={engine}", flush=True)
                result = run_trial(engine, paths, timeout)
                row = {"years":size, "first_year":years[0], "last_year":years[size-1],
                       "trial":trial, "engine":engine, "input_rows":input_rows, **result}
                if result["status"] == "ok":
                    row["throughput_rows_s"] = input_rows / row["runtime_s"]
                records.append(row)
                pd.DataFrame(records).to_csv(out/"trials.csv", index=False)
    trials = pd.DataFrame(records)
    ok = trials.loc[trials.status == "ok"].copy()
    if ok.empty:
        raise RuntimeError("No successful benchmark runs; inspect trials.csv.")
    # Check all successful Spark/Pandas results agree for the same input.
    checks = ok.groupby("years").checksum.nunique()
    if (checks > 1).any():
        raise RuntimeError("Engines produced inconsistent outputs; do not compare timings.")
    counts = ok.groupby(["years","engine"]).size().rename("successful_trials")
    summary = ok.groupby(["years","engine"])[["runtime_s","peak_rss_mib","incremental_peak_mib","throughput_rows_s"]].median().join(counts).reset_index()
    runtime_range = ok.groupby(["years","engine"]).runtime_s.agg(runtime_min_s="min",runtime_max_s="max").reset_index()
    summary = summary.merge(runtime_range, on=["years","engine"])
    summary["requested_trials"] = repeats
    summary.to_csv(out/"summary.csv", index=False)
    paired = summary.pivot(index="years",columns="engine",values="runtime_s")
    if {"pandas","spark"}.issubset(paired.columns):
        speedup = (paired.pandas/paired.spark).rename("pandas_over_spark_speedup").dropna()
        speedup.to_csv(out/"speedup.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for engine, g in summary.groupby("engine"):
        for ax, metric, label in zip(axes, ["runtime_s","peak_rss_mib","throughput_rows_s"],
                                      ["Median runtime (s)","Median peak tree RSS (MiB)","Median input rows/s"]):
            ax.plot(g.years, g[metric], marker="o", label=engine)
            ax.set(xlabel="Number of years", ylabel=label, xticks=sizes)
            ax.legend()
    fig.savefig(out/"benchmark.png", dpi=180)
    plt.close(fig)
    return trials, summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["spark","pandas"], required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    worker(args.worker,args.paths,args.result)
