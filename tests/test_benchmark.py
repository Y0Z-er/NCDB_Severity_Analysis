import pyarrow as pa
import pyarrow.parquet as pq
from ncdb.benchmark import benchmark

def test_equivalent_engines_in_fresh_processes(tmp_path):
    fixture = pa.table({"C_YEAR": ["1999"]*8,
                        "C_HOUR": ["03","3","12","24","UU","08","12",None],
                        "C_SEV": ["1","2","2","1","1","U","1","1"],
                        "P_USER": ["1","1","2","1","1","1","1","1"]})
    pq.write_table(fixture, tmp_path/"y_1999_en.parquet")
    trials, summary = benchmark(tmp_path/"benchmark", repeats=1, sizes=(1,),
                                years=(1999,), directory=tmp_path, timeout=120)
    assert set(trials.status) == {"ok"}, trials.to_string()
    assert trials.checksum.nunique() == 1
    assert set(trials.driver_rows) == {3}
    assert set(trials.fatal_driver_rows) == {2}
    assert set(summary.engine) == {"pandas","spark"}
    assert (tmp_path/"benchmark"/"benchmark.png").is_file()
