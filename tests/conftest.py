import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg", force=True)