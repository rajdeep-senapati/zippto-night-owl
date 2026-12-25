"""Recompute the competition answers with SQLite on the prepared v1.1 dataset."""
from contextlib import closing
import sqlite3
import pandas as pd
import data_pipeline as pipeline


def verify():
    data = pipeline.load_and_prepare()
    answers = pipeline.compute_q1_to_q12(data)
    raw = pd.read_csv(pipeline.resolve_data_dir() / "orders.csv",
                      usecols=["order_id", "status", "source_system"])
    with closing(sqlite3.connect(":memory:")) as db:
        raw.to_sql("orders_raw", db, index=False)
        data["delivered"][["order_id", "customer_id", "city_clean", "since_launch",
                           "gmv", "net_gmv", "refund_gmv", "is_night", "cm_before_store",
                           "delivered_minutes", "promised_minutes"]].to_sql("delivered", db, index=False)
        data["exp_assign"].to_sql("experiment_assignment", db, index=False)
        data["store_night_grid"][["city", "fixed_cost"]].to_sql("calendar", db, index=False)
        db.executescript("""
        CREATE VIEW delivered_since_launch AS SELECT * FROM delivered WHERE since_launch;
        CREATE VIEW delivered_since_launch_night AS SELECT * FROM delivered_since_launch WHERE is_night;
        """)
        results = {qid: db.execute(sql).fetchall() for qid, sql in zip(answers.ID, answers["SQL Query"])}
    print(results)
    expected = {
        "Q1": [(316981,)], "Q2": [("Bengaluru",32123771.74),("Mumbai",29164027.49),
                                   ("Gurugram",17017372.66),("Hyderabad",16815852.52)],
        "Q3": [(16.89,)], "Q4": [("Day",575.30),("Night",475.08)],
        "Q5": [("Day",66.58),("Night",80.31)], "Q6": [(0,97.17),(1,-21.52)],
        "Q7": [("Hyderabad",-52.14)], "Q8": [(85.72,)], "Q9": [("Day",1.81),("Night",2.72)],
        "Q10": [(3702,)], "Q11": [(102224,)], "Q12": [(0.7467,0.6501,14.85)]
    }
    assert results.keys() == expected.keys()
    for key, rows in expected.items():
        actual = results[key]
        assert (actual == rows if key == "Q2" else sorted(actual) == sorted(rows)), key
    answers.to_csv("answers.csv", index=False, encoding="utf-8-sig")
    data["audit_steps"].to_csv("cleaning_audit.csv", index=False)
    experiment = pipeline.compute_experiment_analysis(data)
    experiment["itt_table"].to_csv("experiment.csv", index=False, encoding="utf-8-sig")
    print(experiment["weekly_novelty"].iloc[-1].to_dict())
    scenarios = pipeline.policy_contribution(experiment["user_df"], 2060800)
    assert scenarios.round().tolist() == [-631513, -368266, -892316]
    night = data["delivered"].query("since_launch and is_night")
    assert abs(night.store_cost.sum() - 2060800) < .01
    assert night.groupby("experiment_group").store_cost.sum().round().tolist() == [955309,1105491]
    assert night.groupby("hour_ist").store_cost.sum().round().tolist() == [860804,616061,373786,210149]
    forecast = pipeline.compute_night_forecast(data)
    assert forecast["model"] == "Last week"
    assert forecast["overall"].orders.tail(4).sum() == 14152
    for snippet in answers.Pandas:
        exec(snippet, {"data": data})
    print("12 SQL checks, Pandas snippets, policy, costs and forecast passed")


if __name__ == "__main__":
    verify()
