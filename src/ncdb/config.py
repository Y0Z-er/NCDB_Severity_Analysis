"""Project configuration and Windows-safe Spark/Parquet helpers."""
import os
from pathlib import Path
import sys
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW = DATA_DIR / "raw"
PARQUET = DATA_DIR / "parquet"
PROCESSED = DATA_DIR / "processed"
CASE_PATH = PROCESSED / "collisions"

# Primary output paths used by all notebooks
OUTPUTS_DIR = ROOT / "outputs"
QC_DIR = OUTPUTS_DIR / "01_quality"
EDA_DIR = OUTPUTS_DIR / "02_eda"
MODEL_DIR = OUTPUTS_DIR / "03_model"
RQ_DIR = OUTPUTS_DIR / "04_rq"
BENCH_DIR = OUTPUTS_DIR / "05_benchmark"

REPORTS_DIR = ROOT / "reports"  # reviewed aggregate snapshots only

YEARS = list(range(1999, 2020))
SEED = 42
SPARK_THREADS = int(os.environ.get("NCDB_SPARK_THREADS", min(4, os.cpu_count() or 2)))
if SPARK_THREADS < 1:
    raise ValueError("NCDB_SPARK_THREADS must be positive")
SPARK_MEMORY = os.environ.get("NCDB_SPARK_MEMORY", "4g")

REQUIRED = ["C_YEAR", "C_CASE", "C_SEV", "C_HOUR", "C_WTHR", "P_AGE", "P_USER"]

WEATHER = {
    "1": "Clear",
    "2": "Cloudy",
    "3": "Rain",
    "4": "Snow",
    "5": "Freezing precipitation",
    "6": "Limited visibility",
    "7": "Strong wind",
    "Q": "Other",
}

TIME_LEVELS = ["Morning", "Afternoon", "Evening", "Overnight"]
AGE_LEVELS = ["25-44", "0-24", "45-64", "65+"]
WEATHER_LEVELS = [
    "Clear",
    "Cloudy",
    "Rain",
    "Snow",
    "Freezing precipitation",
    "Limited visibility",
    "Strong wind",
    "Other",
]


def excel_name(year: int) -> str:
    return f"y_{year}_en.xlsx"

def parquet_name(year: int) -> str:
    return f"y_{year}_en.parquet"


def parquet_paths(years=YEARS, directory=PARQUET) -> list[str]:
    files = [(Path(directory) / parquet_name(y)).resolve() for y in years]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing converted Parquet files: " + ", ".join(missing))
    if not files:
        raise ValueError("At least one year is required")
    return [p.as_posix() for p in files]



def spark_session(app_name: str = "NCDB") -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("MPLBACKEND", "Agg")

    # Do not point HADOOP_HOME at an empty directory. Use a correctly configured
    # native installation, or WSL2 if Windows filesystem support is unavailable.

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(f"local[{SPARK_THREADS}]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", SPARK_MEMORY)
        .config("spark.sql.shuffle.partitions", str(SPARK_THREADS * 2))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        # Use Java NIO / disable native Hadoop IO checks that fail on Windows
        .config("spark.hadoop.io.native.lib.available", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.python.worker.reuse", "true")
        .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_cases(spark: SparkSession):
    """Read partitioned collision Parquet directly in Spark via POSIX paths (avoids %3D URI encoding and Windows NativeIO directory scan)."""
    if not (CASE_PATH / "_SUCCESS").is_file():
        raise FileNotFoundError(f"Missing validated dataset marker in {CASE_PATH}; run notebook 02")
    parquet_files = [
        p.resolve().as_posix()
        for p in sorted(Path(CASE_PATH).rglob("*.parquet"))
    ]
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {CASE_PATH}")
    return (
        spark.read
        .option("basePath", Path(CASE_PATH).resolve().as_posix())
        .parquet(*parquet_files)
    )
