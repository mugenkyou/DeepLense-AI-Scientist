"""How far was each released network trained? Read from the release metadata of #731, no network run.

    python training_status.py <DATA>/v2/phase4_checkpoints_v2/meta ../results/training_status.csv
"""

import csv
import json
import sys
from pathlib import Path

rows = []
for path in sorted(Path(sys.argv[1]).glob("[a-z]*.json")):
    m = json.loads(path.read_text())
    loss = [e["train_loss"] for e in m["history"]]
    rows.append([m["run_tag"], m["seed"], m["epochs"], m["stalled_early_ep15"], m["final_train_acc"],
                 m["final_train_loss"], round(loss[-1] / loss[-11] - 1, 3), m["final_nominal_val_acc"]])
with open(sys.argv[2], "w", newline="") as fh:
    out = csv.writer(fh, lineterminator="\n")
    out.writerow(["arm", "seed", "epochs", "stalled_to_epoch_15", "final_train_accuracy", "final_train_loss",
                  "loss_change_last_10_epochs", "nominal_validation_accuracy"])
    out.writerows(rows)
