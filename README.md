# Canadian Road Collision Severity Analysis
**Big Data Analytics — National Collision Database (NCDB), 1999–2019**

**Project members:** Raj Pratap Bam and Sudhan Shrestha.

This project implements a reproducible PySpark data-processing pipeline and an interpretable binomial logistic regression model to investigate the association of time of day, weather and driver age with fatal collision severity in Canada. It also compares local PySpark and Pandas processing performance on increasing dataset sizes. The repository includes six Jupyter notebooks, reusable Python modules, synthetic tests and aggregate empirical results from the completed execution. The original 7,326,713 person records were reduced to 2,462,369 eligible collisions, of which 39,507 were fatal.

## 1. Research questions
1. Is time of day related to the odds that a reported collision is fatal?
2. Is weather related to fatal collision severity?
3. Is driver age related to fatal collision severity?
4. Does the time-of-day association differ across driver age groups?
5. How do PySpark and Pandas compare in runtime, memory and throughput over 1, 5, 10 and 21 years?

The two historical stability periods are 1999–2009 and 2010–2019.

## 2. Setup
Recommended: Python 3.11 or 3.12, 64-bit Java 17 or 21, at least 16 GB RAM if possible (less can work with fewer Spark threads; Pandas full-scale may exceed memory), and ample free disk space. Use the same machine and environment throughout the benchmark. On Windows, WSL2 Ubuntu is recommended for local Spark's filesystem compatibility; Windows PowerShell can also be used if Java and Spark's local filesystem support are working.

### Ubuntu / WSL2 (alternative)
Install Java and Python first. From the cloned repository root:
```bash
java -version
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ncdb-venv --display-name "Python (NCDB)"
export NCDB_SPARK_MEMORY=4g
export NCDB_SPARK_THREADS=4
export SPARK_LOCAL_IP=127.0.0.1
python -m jupyterlab
```

### Windows PowerShell (native)
Install 64-bit Java 17/21, Python 3.11/3.12, verify `JAVA_HOME` points to your JDK installation, and confirm `java -version`.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ncdb-venv --display-name "Python (NCDB)"
$env:NCDB_SPARK_MEMORY = "4g"
$env:NCDB_SPARK_THREADS = "4"
$env:SPARK_LOCAL_IP = "127.0.0.1"
python -m jupyterlab
```
If activation is blocked, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m jupyter lab` instead. If native Spark reports Hadoop/winutils/permission problems, use WSL2 rather than downloading untrusted binaries. Restart the Jupyter kernel after changing Java or Spark settings. Choose **Python (NCDB)** (or the active environment's Python 3 kernel).

## 3. Source data and access
Official access: [Transport Canada National Collision Database](https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a) (Government of Canada Open Government Portal; Open Government Licence – Canada per supplied proposal). Download the English Excel resources for 1999 through 2019. Keep the original dataset names, case, extension and underscores. Place all 21 in `data/raw/`. After cloning the repository, create that directory if it does not exist:

```powershell
New-Item -ItemType Directory -Force data/raw
```

On Linux or WSL2, use `mkdir -p data/raw`. Keep these exact filenames:

```
data/raw/
  y_1999_en.xlsx
  y_2000_en.xlsx
  y_2001_en.xlsx
  y_2002_en.xlsx
  y_2003_en.xlsx
  y_2004_en.xlsx
  y_2005_en.xlsx
  y_2006_en.xlsx
  y_2007_en.xlsx
  y_2008_en.xlsx
  y_2009_en.xlsx
  y_2010_en.xlsx
  y_2011_en.xlsx
  y_2012_en.xlsx
  y_2013_en.xlsx
  y_2014_en.xlsx
  y_2015_en.xlsx
  y_2016_en.xlsx
  y_2017_en.xlsx
  y_2018_en.xlsx
  y_2019_en.xlsx
```
The ingestion manifest reports 7,326,713 records and 23 columns across the 21 files. This is three rows more than the proposal estimate of 7,326,710. Use the observed total for the analysis. Raw Excel files, generated Parquet and bulk outputs are not tracked in Git; the official dataset access link allows reproducibility.

## 4. Notebook execution order and division of work
Each notebook can run in its own kernel because upstream results persist on disk. Open the notebook, select the correct kernel, and Run All. Member 1 should complete and validate 01–03 before Member 2 runs 04–06. Both members need access to the same source or derived data to reproduce all computations. Saved notebook outputs and tracked aggregate evidence can be reviewed without downloading the raw data. The ownership allocation is the project division; the Git history should reflect each member’s actual contributions.

| Module | Notebook | Suggested owner | Persisted output |
|---|---|---|---|
| 1 | `01_data_ingestion.ipynb` | Raj | Yearly Parquet, manifest, data profile |
| 2 | `02_spark_preprocessing.ipynb` | Raj | Collision-level Parquet, quality audit |
| 3 | `03_exploratory_analysis.ipynb` | Raj | EDA CSVs, figures |
| 4 | `04_logistic_regression.ipynb` | Sudhan | Train/test sufficient statistics, model ORs, metrics and figures |
| 5 | `05_research_questions.ipynb` | Sudhan | Hypothesis tests, age-specific ORs, stability and sensitivity |
| 6 | `06_performance_benchmark.ipynb` | Sudhan | Benchmark raw trials, medians, speedup, runtime/memory/throughput figure |

Notebook 06 runs independently after module 01; run last on an otherwise idle machine, with a freshly restarted kernel. Defaults are three trials per engine per data size (24 trials); runtime can be substantial. Run the complete prescribed sizes for final submission.

## 5. Repository layout

The following files and folders constitute the GitHub submission. The report itself is submitted separately.

```text
NCDB_Severity_Analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_spark_preprocessing.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_logistic_regression.ipynb
│   ├── 05_research_questions.ipynb
│   └── 06_performance_benchmark.ipynb
├── src/ncdb/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── clean.py
│   ├── eda.py
│   ├── model.py
│   └── benchmark.py
├── tests/
│   ├── conftest.py
│   ├── test_data_pipeline.py
│   ├── test_model.py
│   └── test_benchmark.py
└── reports/
    ├── 01_quality/
    ├── 02_eda/
    ├── 03_model/
    ├── 04_rq/
    └── 05_benchmark/
```

The following local directories are used or created during execution and are **not** included as bulk data in Git:

- `data/raw/` — official Excel workbooks (download separately).
- `data/parquet/` — converted yearly Parquet and conversion manifest.
- `data/processed/collisions/` — processed dataset partitioned by year; a successful export creates a `_SUCCESS` marker.
- `outputs/` — regenerated local CSV, JSON, TXT and PNG results.

After executing all six notebooks, copy only the five aggregate result folders from `outputs/` to `reports/` if refreshing the tracked evidence. Save notebook outputs and review them before committing.

## 6. Analysis decisions and definitions

| Source field | Processing |
|---|---|
| C_YEAR + C_CASE | Composite collision key (same ID may repeat across years). Assumes C_CASE identifies a collision within each year, as proposal states. |
| C_SEV | 1 = collision with at least one death (fatal outcome 1); 2 = non-fatal injury collision (outcome 0). |
| C_HOUR | 00–05 Overnight; 06–11 Morning (reference); 12–17 Afternoon; 18–23 Evening. Not actual daylight hours. |
| C_WTHR | 1 Clear (reference), 2 Cloudy, 3 Rain, 4 Snow, 5 Freezing precipitation, 6 Limited visibility, 7 Strong wind, Q Other. |
| P_USER | Retain only motor-vehicle drivers (code 1) for driver attributes. Other person records still provide collision metadata consistency checks. |
| P_AGE | Numeric 0–99 (0 = under 1; 99 = 99+). Age proxy = youngest identified motor driver. Groups 0–24, 25–44 (reference), 45–64, 65+. Truly anomalous recorded young ages are not silently discarded. |

The supplied data dictionary distinguishes unknown (U/UU), unavailable (X/XX), not applicable (N/NN) and other (Q): exclude invalid required values, preserve the valid Q weather category. Driver-age missing counts in the raw audit also include non-driver people, while the collision-level exclusions specifically evaluate identified drivers. Exact duplicate person records are removed before aggregation. All recorded collision metadata must be valid/consistent; a case is excluded if it lacks any identified motor driver or any identified driver's age is invalid. Unknown P_USER rows cannot establish driver status. Exclusion reasons use a fixed precedence and do not overlap. Sensitivity: use oldest driver age instead of youngest. Neither age proxy identifies who caused a crash.

The target is **collision fatality conditional on a police-reported injury/death collision**, not collision occurrence, driver fatality, a population fatality rate, or causality. Year is included as a linear centered adjustment; omitted confounders, reporting differences, complete-case selection, nonlinear trends, potential dependence and missing jurisdiction IDs limit inference. Within-year key uniqueness is assumed; metadata conflicts are quarantined, but unidentifiable key collisions cannot be ruled out.

The model is an interpretable unregularized binomial GLM with time×age interaction. Hash split at case level is deterministic. Spark computes grouped counts; Statsmodels fits grouped-binomial maximum likelihood, equivalent to a case-level Bernoulli likelihood up to a constant. Inference uses model-based standard errors (assumes independent collision outcomes and adequate specification); confidence intervals are nominal and individual coefficient/contrast p-values are exploratory. Primary four omnibus tests are Holm-adjusted. Sparse/unidentifiable fits fail explicitly or warn about large standard errors; inspect the data, document any revised category groups and rerun all models. Period comparisons are sensitivity checks, not formal equality tests of effects.

## 7. Results and experimental evidence

The executed notebooks and aggregate result files document the completed Windows run. New local runs write results to `outputs/`; reviewed results are preserved in `reports/`. Re-running on a different machine may change benchmark timings.

### Data quality and exploratory analysis

| Measurement | Result |
|---|---:|
| Original person records | 7,326,713 |
| Exact duplicate rows removed | 1,596 |
| Valid distinct collision keys | 2,786,266 |
| Excluded collisions | 323,897 |
| Retained collisions | 2,462,369 |
| Fatal collisions | 39,507 |
| Fatal share of retained collisions | 1.6044% |

Overnight collisions had the highest descriptive fatal share (3.709%), compared with 1.200% in the afternoon. Limited visibility had a fatal share of 2.792%, and the 65+ youngest-driver age group had a fatal share of 2.564%. These are percentages among retained reported collisions, not collision occurrence risk per trip or distance travelled.

### Statistical model and hypothesis tests

The deterministic split contains 1,969,329 training collisions and 493,040 test collisions. All four primary likelihood-ratio tests (time, weather, age, and time-by-age interaction) were significant after Holm correction at the 5% level. The qualitative conclusions remained consistent across the two historical periods and the oldest-driver sensitivity analysis.

| Held-out metric | Result |
|---|---:|
| ROC AUC | 0.626810 |
| Average precision | 0.027476 |
| Test fatal prevalence | 1.5869% |
| Brier score | 0.015555 |
| Constant-probability baseline Brier score | 0.015617 |
| Accuracy at 0.5 threshold | 98.4131% |
| Precision, recall and F1 at 0.5 threshold | 0 |

The model is used mainly for association analysis; the default 0.5 threshold predicts no fatal collisions, so high accuracy does not imply strong predictive performance. At age 25–44, the adjusted overnight-versus-morning odds ratio is 3.250 (95% CI 3.076–3.433).

### Performance benchmark

Latest completed Windows execution (December 15, 2026): Python 3.12.10, Pandas 2.2.3, PySpark 4.0.1, PyArrow 20.0.0, 12 logical CPUs, 15.71 GiB RAM, local Spark with four threads and a 4 GB driver-memory setting. Three trials per engine and size (24 total); all succeeded and output checksums matched across engines at each size.

| Years | Input rows | Pandas runtime (s) | Spark runtime (s) | Pandas / Spark | Pandas peak RSS (MiB) | Spark peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 413,509 | 1.21 | 4.80 | 0.25× | 228.98 | 1,277.83 |
| 5 | 2,072,017 | 5.66 | 5.81 | 0.97× | 779.68 | 1,151.57 |
| 10 | 3,932,835 | 10.70 | 5.97 | 1.79× | 1,397.98 | 1,275.25 |
| 21 | 7,326,713 | 20.80 | 7.07 | 2.94× | 2,536.76 | 1,289.24 |

Pandas was faster at one year and marginally faster at five years; Spark was faster at ten and 21 years. At full scale, Spark ran in 7.07 s versus 20.80 s for Pandas (2.94× speedup, 66.01% lower median runtime), with 49.18% lower sampled peak process-tree RSS. Full-scale median throughput was approximately 1,036,142 rows/s for Spark and 352,181 rows/s for Pandas. Spark initialization and warm-up are excluded from the timed operation. Results describe local single-machine processing, not cluster scaling.

### Result files

| Result folder | Evidence |
|---|---|
| [01_quality](reports/01_quality/) | Ingestion manifest, cleaning audit and yearly exclusions |
| [02_eda](reports/02_eda/) | Six descriptive tables and three EDA figures |
| [03_model](reports/03_model/) | Grouped split, model summary, adjusted odds ratios, evaluation and ROC/PR figure |
| [04_rq](reports/04_rq/) | Primary and sensitivity hypothesis tests, coefficients and time-within-age contrasts |
| [05_benchmark](reports/05_benchmark/) | Benchmark environment, raw trials, median summary, speedup and figure |

## 8. Testing
Run from repository root with the active virtual environment:
```bash
python -m pytest -q
```
The tests use miniature fictional workbooks and synthetic grouped binomial counts to check implementation behavior, not the Transport Canada findings. Six synthetic tests passed in the review environment. The completed Windows outputs matched the previous data-quality, EDA and statistical CSVs; all new benchmark checksums also matched. Windows Spark compatibility depends on the local Java and filesystem configuration.
