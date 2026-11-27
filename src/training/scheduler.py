"""
Schedulers for dynamically updating hyperparameter penalties during training.
"""

import dataclasses
import enum
import math

# The fraction of the previous violation that the current violation must drop
# below to avoid a penalty bump. E.g., 0.95 means the violation must improve by
# at least 5% every check interval.
TAU = 0.95

# The multiplicative factor applied to the penalty weight when the violation
# stalls.
GAMMA = 5.0

# The decay factor applied to the penalty weight when the constraint is
# well-satisfied.
GAMMA_DOWN = 2.0

# The constraint violation must drop below this fraction of the last check
# violation to trigger penalty relaxation.
DECAY_TAU = 0.5

# START_W: The default starting penalty weight. For a constraint whose full
# violation is of order 1, it costs 0.5 * START_W = 50, on a par with the
# supernova term w_sn * l_sn at chi^2/N = 5.
START_W = 100.0

# MAX_W: The absolute maximum value the penalty weight is allowed to reach.
# It is sized for violations of order 1: at MAX_W a violation of 0.1 costs
# 50, the size of the supernova term at chi^2/N = 5.
MAX_W = 1e4


class PenaltyAction(enum.Enum):
  """Possible outcomes of an adaptive penalty check."""

  STEADY = "steady"
  BUMPED = "bumped"
  DECAYED = "decayed"


@dataclasses.dataclass
class AdaptivePenaltyState:
  """
  Manages state and update logic for an Augmented Lagrangian penalty weight.
  It tracks an Exponential Moving Average (EMA) of the constraint violation,
  scales up the penalty weight if the violation stalls, and relaxes it when
  the constraint is well-satisfied. Decay returns the weight to w_min, its
  starting pressure, and never below it.
  """

  w_penalty: float = START_W
  w_min: float = START_W
  ema_violation: float = 1.0
  last_check_violation: float = float("inf")

  def update(
    self,
    current_violation: float,
    step: int,
    check_interval: int = 500,
  ) -> PenaltyAction:
    """
    Updates the internal state with the latest violation.
    Returns PenaltyAction indicating whether the penalty weight was bumped,
    decayed, or stayed steady.
    """
    self._update_ema(current_violation, step)

    action = PenaltyAction.STEADY
    if step > 0 and step % check_interval == 0:
      if self.last_check_violation < float("inf"):
        if self.ema_violation > TAU * self.last_check_violation:
          self.w_penalty = min(self.w_penalty * GAMMA, MAX_W)
          action = PenaltyAction.BUMPED
        elif self.ema_violation < DECAY_TAU * self.last_check_violation:
          self.w_penalty = max(self.w_penalty / GAMMA_DOWN, self.w_min)
          action = PenaltyAction.DECAYED
      self.last_check_violation = self.ema_violation

    return action

  def _update_ema(self, current_violation: float, step: int) -> None:
    """
    Updates the Exponential Moving Average (EMA) of the violation.
    """
    if step == 0:
      self.ema_violation = current_violation
    else:
      self.ema_violation = 0.9 * self.ema_violation + 0.1 * current_violation


def _sgdr_cycle(
  step: int, kick_period_0: int, kick_period_mult: float
) -> tuple[int, float, float]:
  """
  The index, start and length of the SGDR cycle containing step. The cycle
  lengths grow geometrically, T_n = T_0 M^n, and each cycle starts where the
  one before it ends, at T_0 (M^n - 1) / (M - 1).
  """
  cycle = 0
  cycle_start = 0.0
  cycle_length = float(kick_period_0)
  while step >= cycle_start + cycle_length:
    cycle += 1
    cycle_start += cycle_length
    cycle_length *= kick_period_mult
  return cycle, cycle_start, cycle_length


def sgdr_learning_rate(
  step: int,
  learning_rate: float,
  peak_learning_rate: float,
  kick_period_0: int,
  kick_period_mult: float,
  max_impulse_steps: int,
) -> float:
  """
  The learning rate at step of a periodic schedule that kicks the model out
  of local minima. Each SGDR cycle starts at peak_learning_rate, decays on a
  cosine to learning_rate, and stays there until the next cycle.

  The decay lasts a fifth of the cycle, capped at max_impulse_steps to
  prevent extended high-learning-rate burns in late geometric cycles
  (Loshchilov & Hutter 2017; WSD paradigm).
  """
  _, cycle_start, cycle_length = _sgdr_cycle(
    step, kick_period_0, kick_period_mult
  )
  decay_length = min(cycle_length / 5.0, float(max_impulse_steps))
  progress = min((step - cycle_start) / decay_length, 1.0)
  cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
  return learning_rate + (peak_learning_rate - learning_rate) * cosine_val


def sgdr_cycle_index(
  step: int, kick_period_0: int, kick_period_mult: float
) -> int:
  """The index of the SGDR cycle containing step (see _sgdr_cycle)."""
  return _sgdr_cycle(step, kick_period_0, kick_period_mult)[0]


def full_cycle_without_improvement(
  step: int,
  last_improvement_step: int,
  kick_period_0: int,
  kick_period_mult: float,
) -> bool:
  """
  True once step has entered the second SGDR cycle after the one containing
  last_improvement_step, i.e. one complete cycle has passed with no
  improvement. Counting in whole cycles means a run always reaches the
  restart that follows its last improvement, and stops before starting the
  next one.
  """
  improvement_cycle = sgdr_cycle_index(
    last_improvement_step, kick_period_0, kick_period_mult
  )
  current_cycle = sgdr_cycle_index(step, kick_period_0, kick_period_mult)
  return current_cycle >= improvement_cycle + 2
