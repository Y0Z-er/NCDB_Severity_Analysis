import numpy as np
import pandas as pd
from ncdb.config import TIME_LEVELS, AGE_LEVELS, WEATHER_LEVELS, spark_session
from ncdb.model import fit, omnibus_tests, odds_ratios, time_contrasts, evaluate, grouped_split


def test_grouped_logistic_and_rqs(tmp_path):
    data = []
    rng = np.random.default_rng(51)
    for split in ["train", "test"]:
        for year in [1999, 2009, 2010, 2019]:
            for ti, hour in enumerate(TIME_LEVELS):
                for ai, age in enumerate(AGE_LEVELS):
                    for wi, weather in enumerate(WEATHER_LEVELS):
                        prob = 1 / (1 + np.exp(4.5 - 0.2 * ti - 0.15 * ai + 0.10 * wi - 0.1 * ti * ai))
                        n = 200 if split == "train" else 50
                        data.append(
                            dict(
                                split=split,
                                year=year,
                                time_group=hour,
                                age_group=age,
                                weather=weather,
                                n=n,
                                fatal_n=rng.binomial(n, prob),
                            )
                        )
    df = pd.DataFrame(data)
    train, test = df[df.split == "train"], df[df.split == "test"]
    model = fit(train)
    assert model.result.converged
    assert len(odds_ratios(model)) > 10
    tests = omnibus_tests(train, model)
    assert len(tests) == 4
    assert tests.holm_p.between(0, 1).all()
    tests.to_csv(tmp_path / "hypothesis_tests.csv", index=False)
    assert len(time_contrasts(model)) == 12
    time_contrasts(model).to_csv(tmp_path / "contrasts.csv", index=False)
    metrics = evaluate(model, train, test, tmp_path)
    assert metrics["test_collisions"] == test.n.sum()
    assert metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"] == test.n.sum()
    assert 0 <= metrics["roc_auc"] <= 1
    assert (tmp_path / "model_roc_pr.png").is_file()


def test_collision_split():
    spark = spark_session("split test")
    try:
        pdf = pd.DataFrame(
            [(1999, str(i), i % 2, "Morning", "Clear", "25-44", 70) for i in range(100)],
            columns=["year", "case_id", "fatal", "time_group", "weather", "age_group", "oldest_driver_age"],
        )
        cases = spark.createDataFrame(pdf)
        a = grouped_split(cases)
        b = grouped_split(cases, use_oldest=True)
        assert a.n.sum() == b.n.sum() == 100
        assert a.fatal_n.sum() == b.fatal_n.sum() == 50
        assert set(a.split) == {"train", "test"}
        assert b.age_group.unique().tolist() == ["65+"]
        assert a.groupby("split").n.sum().equals(b.groupby("split").n.sum())
    finally:
        spark.stop()