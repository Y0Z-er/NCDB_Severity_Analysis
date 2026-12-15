"""Member 1: distributed summaries; only aggregate tables are collected."""
import pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from .config import TIME_LEVELS, AGE_LEVELS, WEATHER_LEVELS

def tabulate(cases, *keys):
    return (cases.groupBy(*keys)
            .agg(F.count("*").alias("collisions"), F.sum("fatal").alias("fatal_collisions"))
            .withColumn("fatal_pct", 100 * F.col("fatal_collisions") / F.col("collisions"))
            .orderBy(*keys).toPandas())

def explore(cases, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {"year": ["year"], "hour": ["hour"], "time": ["time_group"],
              "weather": ["weather"], "age": ["age_group"], "time_age": ["time_group", "age_group"]}
    tables = {name: tabulate(cases, *keys) for name, keys in groups.items()}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    hourly = tables["hour"]
    axes[0].bar(hourly.hour, hourly.collisions, color="#3679A2")
    axes[0].set(ylabel="Collision count", title="Reported collisions by hour (retained cases)")
    axes[1].plot(hourly.hour, hourly.fatal_pct, marker="o", color="#B44B35")
    axes[1].set(xlabel="Hour of day", ylabel="Fatal collisions (%)", xticks=range(24))
    fig.savefig(out / "eda_hour.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, name, field, levels in [(axes[0], "weather", "weather", WEATHER_LEVELS),
                                      (axes[1], "age", "age_group", AGE_LEVELS)]:
        table = tables[name].set_index(field).reindex(levels).dropna(subset=["fatal_pct"])
        axis.barh(table.index, table.fatal_pct, color="#3679A2")
        axis.invert_yaxis()
        axis.set(xlabel="Fatal collisions (%)", title=f"Unadjusted fatal share by {name}")
        for i, (_, row) in enumerate(table.iterrows()):
            axis.annotate(f"n={int(row.collisions):,}", (row.fatal_pct, i),
                          xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        axis.margins(x=0.35)
    fig.savefig(out / "eda_weather_age.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    pivot = tables["time_age"].pivot(index="age_group", columns="time_group", values="fatal_pct")
    pivot.reindex(index=AGE_LEVELS, columns=TIME_LEVELS).T.plot(marker="o", ax=ax)
    ax.set(ylabel="Fatal collisions (%)", xlabel="Time of day", title="Unadjusted fatal share: time × driver age")
    ax.legend(title="Youngest driver age")
    fig.savefig(out / "eda_time_age.png", dpi=180)
    plt.close(fig)
    return tables
