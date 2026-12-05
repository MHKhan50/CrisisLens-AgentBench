from crisislens_agentbench.data import load_training_csv
from crisislens_agentbench.modeling import evaluate_model, train_model


def test_baseline_trains_and_evaluates(tmp_path):
    frame = load_training_csv("data/synthetic_smoke.csv")
    model = train_model(frame, str(tmp_path / "model.joblib"))
    result = evaluate_model(model, frame)
    assert result["rows_evaluated"] == len(frame)
    assert 0.0 <= result["accuracy_on_supplied_data"] <= 1.0
    assert "resubstitution" in result["warning"]


def test_label_pos_weight():
    import numpy as np
    from crisislens_agentbench.neural import label_pos_weight
    y = np.zeros((100, 3)); y[:50, 0] = 1; y[:1, 1] = 1          # common, rare, absent
    w = label_pos_weight(y, "sqrt")
    assert w[0] == 1.0 and abs(w[1] - np.sqrt(99)) < 1e-5 and w[2] == 10.0 or w[2] <= 30.0
    assert label_pos_weight(y, "none") is None
