"""Member 1: Spark audit, collision-level aggregation, feature engineering."""
from pyspark.sql import functions as F
from pyspark import StorageLevel
from .config import REQUIRED, WEATHER

def norm(c):
    return F.upper(F.trim(F.col(c).cast("string")))

def safe_int(c):
    # Input normalized to raw strings; never cast U/UU/X/NN to an integer.
    return F.expr(f"try_cast(`{c}` AS INT)")

def key_is_valid():
    return (F.col("year").isNotNull() & F.col("year").between(1999, 2019)
            & F.col("case_id").isNotNull() & (F.length("case_id") > 0)
            & ~F.col("case_id").rlike("^[UXNQ]+$"))

def row_fields(raw):
    return (raw.select(*(norm(c).alias(c) for c in REQUIRED))
            .withColumn("year", safe_int("C_YEAR"))
            .withColumn("case_id", F.col("C_CASE"))
            .withColumn("hour", safe_int("C_HOUR"))
            .withColumn("age", safe_int("P_AGE"))
            .withColumn("sev", safe_int("C_SEV"))
            .withColumn("driver_code", safe_int("P_USER")))

def clean_and_aggregate(raw):
    """One row per (C_YEAR, C_CASE), with youngest driver age.
    All collision-level attributes must be valid and consistent on every person row.
    Require at least one P_USER=1 and known age for every identified motor driver.
    """
    absent = set(REQUIRED) - set(raw.columns)
    if absent:
        raise ValueError(f"Missing columns {absent}")
    raw_count = raw.count()
    dedup = raw.dropDuplicates().persist(StorageLevel.MEMORY_AND_DISK)
    dedup_count = dedup.count()
    rows = row_fields(dedup)
    valid_key = rows.where(key_is_valid()).persist(StorageLevel.MEMORY_AND_DISK)
    valid_count = valid_key.count()
    # Audit unknown / invalid values (counts are person rows, before driver filter).
    flags = {"C_SEV": F.col("sev").isin(1, 2),
             "C_HOUR": F.col("hour").between(0, 23),
             "C_WTHR": F.col("C_WTHR").isin(list(WEATHER)),
             "P_AGE": F.col("age").between(0, 99),
             "P_USER": F.col("driver_code").isin(1, 2, 3, 4, 5)}
    invalid = valid_key.agg(*[
        F.sum(F.when(ok, 0).otherwise(1)).alias(field) for field, ok in flags.items()
    ]).first().asDict()
    # A collision may have multiple people. Never count each person as a collision.
    metadata = valid_key.groupBy("year", "case_id").agg(
        F.count("*").alias("person_rows"),
        F.min("hour").alias("hour"), F.max("hour").alias("hour_max"),
        F.min("sev").alias("severity"), F.max("sev").alias("sev_max"),
        F.min("C_WTHR").alias("weather_code"), F.max("C_WTHR").alias("weather_max"),
        F.sum(F.when(flags["C_HOUR"] & flags["C_SEV"] & flags["C_WTHR"], 0)
              .otherwise(1)).alias("invalid_meta_rows"))
    drivers = valid_key.where(F.col("driver_code") == 1)
    driver_summary = drivers.groupBy("year", "case_id").agg(
        F.count("*").alias("driver_rows"),
        F.min(F.when(flags["P_AGE"], F.col("age"))).alias("driver_age"),
        F.max(F.when(flags["P_AGE"], F.col("age"))).alias("oldest_driver_age"),
        F.sum(F.when(flags["P_AGE"], 0).otherwise(1)).alias("invalid_driver_ages"))
    joined = (metadata.join(driver_summary, ["year", "case_id"], "left")
              .withColumn("exclusion", F.when(F.col("driver_rows").isNull(), "No motor driver")
                          .when(F.col("invalid_meta_rows") > 0, "Invalid collision attributes")
                          .when((F.col("hour") != F.col("hour_max")) |
                                (F.col("severity") != F.col("sev_max")) |
                                (F.col("weather_code") != F.col("weather_max")), "Conflicting collision attributes")
                          .when(F.col("invalid_driver_ages") > 0, "Unknown/invalid driver age")
                          .otherwise("Retained"))
              .persist(StorageLevel.MEMORY_AND_DISK))
    flow = {r.exclusion: r["count"] for r in joined.groupBy("exclusion").count().collect()}
    by_year = joined.groupBy("year", "exclusion").count().orderBy("year", "exclusion").toPandas()
    n_driver = drivers.count()
    weather_map = F.create_map(*[F.lit(x) for pair in WEATHER.items() for x in pair])
    cases = (joined.where(F.col("exclusion") == "Retained")
             .withColumn("fatal", (F.col("severity") == 1).cast("int"))
             .withColumn("time_group", F.when(F.col("hour") < 6, "Overnight")
                         .when(F.col("hour") < 12, "Morning")
                         .when(F.col("hour") < 18, "Afternoon").otherwise("Evening"))
             .withColumn("weather", weather_map[F.col("weather_code")])
             .withColumn("age_group", F.when(F.col("driver_age") < 25, "0-24")
                         .when(F.col("driver_age") < 45, "25-44")
                         .when(F.col("driver_age") < 65, "45-64").otherwise("65+"))
             .select("year", "case_id", "fatal", "hour", "time_group", "weather",
                     "weather_code", "driver_age", "oldest_driver_age", "age_group",
                     "person_rows", "driver_rows").persist(StorageLevel.MEMORY_AND_DISK))
    cases.count()  # materialize before releasing intermediates
    for df in (dedup, valid_key, joined):
        df.unpersist()
    audit = {"raw_person_rows": raw_count, "exact_duplicate_person_rows": raw_count-dedup_count,
             "deduplicated_person_rows": dedup_count, "invalid_collision_key_person_rows": dedup_count-valid_count,
             "valid_key_person_rows": valid_count, "valid_key_motor_driver_rows": n_driver,
             "invalid_codes_by_field_person_rows": invalid, "collision_exclusion_counts": flow,
             "distinct_valid_keys": sum(flow.values()), "retained_collisions": flow.get("Retained", 0)}
    return cases, audit, by_year
