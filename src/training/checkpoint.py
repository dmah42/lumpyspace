import dataclasses
import json
import os

from src.training.constraints import ConstraintState
from src.training.selection import SCORE_TERMS


@dataclasses.dataclass
class ConstraintStates:
  """Augmented Lagrangian state for each constraint."""

  efe: ConstraintState
  energy: ConstraintState
  expand: ConstraintState
  shear: ConstraintState
  spatial: ConstraintState


@dataclasses.dataclass
class TrainingState:
  """
  State of one checkpoint: what a run needs to resume from it, and the scores
  of the step it was taken at.
  """

  step: int
  l_sn: float
  score: float
  score_terms: dict[str, float]
  constraints: ConstraintStates


def save_meta(meta_path: str, state: TrainingState) -> None:
  """
  Serializes the training state to a JSON .meta sidecar file.
  """
  with open(meta_path, "w") as meta_f:
    json.dump(dataclasses.asdict(state), meta_f, indent=2)


def _require(data: dict, keys: set[str], what: str) -> None:
  missing = keys - set(data.keys())
  if missing:
    raise ValueError(f"Invalid .meta file. Missing {what} keys: {missing}")


def _parse_constraint(c_data: dict) -> ConstraintState:
  _require(
    c_data,
    {"lambda_val", "w_penalty", "ema_violation", "last_check_violation"},
    "constraint",
  )
  return ConstraintState(
    lambda_val=float(c_data["lambda_val"]),
    w_penalty=float(c_data["w_penalty"]),
    ema_violation=float(c_data["ema_violation"]),
    last_check_violation=float(c_data["last_check_violation"]),
  )


def load_meta(meta_path: str) -> TrainingState:
  """
  Reads the JSON .meta sidecar file and strictly validates the presence
  of all required keys for training resumption. No fallbacks.

  Raises:
    FileNotFoundError: If the .meta file does not exist.
    ValueError: If the JSON is invalid or missing required keys.
  """
  if not os.path.exists(meta_path):
    raise FileNotFoundError(f"Cannot resume: Meta file missing at {meta_path}.")

  try:
    with open(meta_path) as meta_f:
      data = json.load(meta_f)
  except json.JSONDecodeError as e:
    raise ValueError("Incompatible .meta JSON file") from e

  _require(
    data, {"step", "l_sn", "score", "score_terms", "constraints"}, "required"
  )
  _require(data["score_terms"], set(SCORE_TERMS), "score term")
  _require(
    data["constraints"],
    {"efe", "energy", "expand", "shear", "spatial"},
    "constraint",
  )

  constraints = data["constraints"]
  return TrainingState(
    step=int(data["step"]),
    l_sn=float(data["l_sn"]),
    score=float(data["score"]),
    score_terms={k: float(data["score_terms"][k]) for k in SCORE_TERMS},
    constraints=ConstraintStates(
      efe=_parse_constraint(constraints["efe"]),
      energy=_parse_constraint(constraints["energy"]),
      expand=_parse_constraint(constraints["expand"]),
      shear=_parse_constraint(constraints["shear"]),
      spatial=_parse_constraint(constraints["spatial"]),
    ),
  )


@dataclasses.dataclass
class FailedStep:
  """
  The inputs of a training step that raised, or whose loss or updated
  weights were not finite, besides the model, the optimiser state and the
  data, with the metrics the step returned: none when it raised. key holds
  the words of the step's PRNG key.
  """

  step: int
  learning_rate: float
  key: list[int]
  lambdas: dict[str, float]
  w_penalties: dict[str, float]
  metrics: dict[str, float]


def save_failed_meta(meta_path: str, failed: FailedStep) -> None:
  """Serializes a failed step to a JSON .meta sidecar file."""
  with open(meta_path, "w") as meta_f:
    json.dump(dataclasses.asdict(failed), meta_f, indent=2)


def load_failed_meta(meta_path: str) -> FailedStep:
  """
  Reads a failed step's JSON .meta sidecar file, requiring every field.

  Raises:
    FileNotFoundError: If the .meta file does not exist.
    ValueError: If the JSON is invalid or missing required keys.
  """
  if not os.path.exists(meta_path):
    raise FileNotFoundError(f"No failed step at {meta_path}.")

  try:
    with open(meta_path) as meta_f:
      data = json.load(meta_f)
  except json.JSONDecodeError as e:
    raise ValueError("Incompatible .meta JSON file") from e

  _require(
    data,
    {"step", "learning_rate", "key", "lambdas", "w_penalties", "metrics"},
    "failed step",
  )
  return FailedStep(
    step=int(data["step"]),
    learning_rate=float(data["learning_rate"]),
    key=[int(word) for word in data["key"]],
    lambdas={k: float(v) for k, v in data["lambdas"].items()},
    w_penalties={k: float(v) for k, v in data["w_penalties"].items()},
    metrics={k: float(v) for k, v in data["metrics"].items()},
  )


def load_best(meta_path: str) -> tuple[int | None, float]:
  """
  Returns (step, score) from the best checkpoint's .meta file, or (None, inf)
  when no best checkpoint has been saved yet.
  """
  if not os.path.exists(meta_path):
    return None, float("inf")
  state = load_meta(meta_path)
  return state.step, state.score
