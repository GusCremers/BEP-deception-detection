# Chance range of PR-AUC on DECOUR fold 01: PR-AUC of 20,000 random score vectors against the fold's real label counts.
# Backs up the EXP-05 label-shuffle check: is the shuffled transformer's PR-AUC within what random scores reach?
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score  # same PR-AUC function as the pipeline

RESULTS = Path(__file__).resolve().parents[1] / "results"
N_DRAWS = 20_000

shuffle = json.loads((RESULTS / "test_decour.json").read_text())["label_shuffle"]
n, n_pos = shuffle["n"], shuffle["n_pos"]
y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)]

rng = np.random.default_rng(42)
draws = np.array([average_precision_score(y, rng.random(n)) for _ in range(N_DRAWS)])

out = {
    "group": shuffle["group"], "n": n, "n_pos": n_pos, "n_draws": N_DRAWS, "seed": 42,
    "observed_shuffle_pr_auc": shuffle["pr_auc"], "base_rate": shuffle["base_rate"],
    "random_mean": float(draws.mean()),
    "random_p2_5": float(np.percentile(draws, 2.5)), "random_p97_5": float(np.percentile(draws, 97.5)),
    "share_draws_ge_observed": float((draws >= shuffle["pr_auc"]).mean()),
}
(RESULTS / "exp05_shuffle_chance_range.json").write_text(json.dumps(out, indent=1))
for key, value in out.items():
    print(f"{key}: {value}")
