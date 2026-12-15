"""Synthetic fixtures only; no NCDB empirical results."""
import pytest
from openpyxl import Workbook
from ncdb.config import REQUIRED, spark_session
from ncdb.ingest import convert_all, validate_manifest
from ncdb.clean import clean_and_aggregate
from ncdb.eda import explore

def write_excel(raw, year, rows):
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Data")
    ws.append([*REQUIRED, "P_ID"])
    for case, sev, hour, weather, age, user, pid in rows:
        ws.append([year, case, sev, hour, weather, age, user, pid])
    wb.save(raw / f"y_{year}_en.xlsx")

def test_pipeline(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    parquet = tmp_path / "parquet"
    write_excel(raw, 1999, [
        ("0001",1,"03",3,19,1,1), ("0001",1,"03",3,19,1,1), # exact duplicate
        ("0001",1,"03",3,70,1,2), ("0001",1,"03",3,8,2,3),
        ("0002",2,12,"Q",44,1,1),
        ("0003",2,12,1,33,2,1), # no driver
        ("0004",2,12,1,"UU",1,1), # invalid age
        ("0005",2,12,1,25,1,1), ("0005",1,12,1,28,2,2), # conflict
        ("0006",2,"UU",1,25,1,1), # invalid metadata
        ("UU",2,15,1,25,1,1), # invalid key
    ])
    write_excel(raw, 2000, [("0001",2,18,1,65,1,1)])
    reports = convert_all((1999,2000), raw, parquet)
    assert sum(r["row_count"] for r in reports)==12
    validate_manifest(parquet, (1999,2000))
    paths = [str(parquet/f"y_{y}_en.parquet") for y in (1999,2000)]
    spark = spark_session("synthetic test")
    try:
        cases, audit, by_year = clean_and_aggregate(spark.read.parquet(*paths))
        result = {(r.year,r.case_id):r for r in cases.collect()}
        assert len(result) == 3
        assert result[(1999,"0001")].driver_age == 19
        assert result[(1999,"0001")].oldest_driver_age == 70
        assert result[(1999,"0001")].fatal == 1
        assert result[(1999,"0002")].weather == "Other"
        assert result[(2000,"0001")].age_group == "65+"
        assert audit["exact_duplicate_person_rows"] == 1
        assert audit["invalid_collision_key_person_rows"] == 1
        assert audit["collision_exclusion_counts"] == {
            "Retained":3, "No motor driver":1, "Unknown/invalid driver age":1,
            "Invalid collision attributes":1, "Conflicting collision attributes":1}
        explore(cases,tmp_path/"eda")
        assert (tmp_path/"eda"/"eda_hour.png").is_file()
        cases.unpersist()
    finally:
        spark.stop()

def test_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="y_1999_en.xlsx"):
        convert_all((1999,), tmp_path, tmp_path/"converted")


def test_weather_labels_and_missing_parquet(tmp_path):
    from ncdb.config import WEATHER, WEATHER_LEVELS, parquet_paths
    assert WEATHER["5"] == "Freezing precipitation"
    assert WEATHER["6"] == "Limited visibility"
    assert set(WEATHER.values()) == set(WEATHER_LEVELS)
    with pytest.raises(FileNotFoundError, match="y_1999_en.parquet"):
        parquet_paths((1999,), tmp_path)
