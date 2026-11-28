"""Confirm the history loss-design decision survives the patience amendment.

Retrains the history family's one-step-loss selection run without early
stopping (validation only) and records whether it beats the 10-step run.
"""
import json

from physics_informed_dynamics.experiment import RESULTS, set_threads, training_data
from physics_informed_dynamics.models import ModelConfig
from physics_informed_dynamics.training import TrainConfig, train_model

out = RESULTS / "amendment-check.json"
if out.exists():
    raise SystemExit("already checked")
set_threads(8)
sel = json.loads((RESULTS / "selection.json").read_text())
fam = sel["families"]["history"]
tw, vw, norm, _ = training_data()
tc = TrainConfig(**{**fam["train"], "train_horizon": 1}, **sel["train_common"], seed=0)
_, result = train_model(ModelConfig(**fam["model"]), tc, tw, vw, norm)
one = result["summary"]["selected_val_rollout10"]
ten = sel["loss_design_decisions"]["history"]["val_rollout10_by_train_horizon"]["10"]
record = {"history_one_step_val_rollout10_no_early_stop": one, "history_ten_step": ten,
          "decision_unchanged": ten < one, "selected_epoch": result["summary"]["selected_epoch"]}
out.write_text(json.dumps(record, indent=1) + "\n")
print(record)
if not record["decision_unchanged"]:
    raise SystemExit("loss-design decision would change: stop and re-freeze")
