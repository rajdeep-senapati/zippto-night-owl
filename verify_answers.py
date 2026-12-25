"""Validate the competition answers on the prepared v1.1 dataset."""
import data_pipeline as pipeline


def verify():
    data = pipeline.load_and_prepare()
    answers = pipeline.compute_q1_to_q12(data)
    expected = ["316,981","1. Bengaluru: ₹32,123,771.74 | 2. Mumbai: ₹29,164,027.49 | 3. Gurugram: ₹17,017,372.66 | 4. Hyderabad: ₹16,815,852.52","16.89%","Night: ₹475.08 | Day: ₹575.30","Night: 80.31% | Day: 66.58%","Night: ₹-21.52 | Day: ₹97.17","Hyderabad (₹-52.14/order)","85.72%","Night: 2.72% | Day: 1.81%","3,702 (1,133 exact + 2,569 cross-system/spelling)","102,224","Free Delivery: 0.7467 | Control: 0.6501 | Lift: +14.85%"]
    assert answers.ID.tolist() == [f"Q{i}" for i in range(1, 13)]
    assert answers.Answer.tolist() == expected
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
    print("12 answer regression checks, Pandas snippets, policy, costs and forecast passed")


if __name__ == "__main__":
    verify()
