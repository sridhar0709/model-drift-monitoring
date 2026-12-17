from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss


def monitor(seed=712):
    rng = np.random.default_rng(seed)

    def cohort(shift):
        x = rng.normal(size=(6000, 3))
        x[:, 0] += shift
        score = x[:, 0] * (1.4 - 1.6 * shift) + 0.7 * x[:, 1] - 0.8
        return (x, rng.binomial(1, 1 / (1 + np.exp(-score))))
    x, y = cohort(0)
    model = LogisticRegression().fit(x, y)
    metrics = []
    for shift in (0, 1):
        z, truth = cohort(shift)
        prob = model.predict_proba(z)[:, 1]
        metrics.append(dict(auc=roc_auc_score(truth, prob), brier=brier_score_loss(truth, prob), feature_shift=(z[:, 0].mean() - x[:, 0].mean()) / x[:, 0].std()))
    ref, live = metrics
    return dict(reference=ref, current=live, drift_alert=bool(abs(live['feature_shift']) > 0.5), decision='Pause and investigate' if ref['auc'] - live['auc'] > 0.05 else 'Continue')


if __name__ == "__main__":
    result = monitor()
    print(result["decision"])
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2) + "\n")
