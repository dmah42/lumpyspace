# Run notes: part 9

Source material for blog post 9. Everything before it is in
[part 8](/blog/lumpyspace8/), whose "What's next" sets up this post: the data
gate, the field equations pressed harder from the start (a radical attempt
first, then a starting weight of 0.1), then the light cone.

## Runs and the code each used

| run | code | EFE start weight | notes |
| --- | --- | --- | --- |
| C (the false step) | `e887f15` + an uncommitted constant-cost EFE floor, since discarded | 0.01, then the floor | started fresh at 0.01, resumed onto the floor after step 1000; logs and checkpoints not kept |
| D | `e887f15` + uncommitted `EFE_START_W = 0.1` in `src/training/trainer.py` | 0.1 | started fresh 2026-12-04; `checkpoints/`, `logs/` |
| E | `e887f15` + 0.1 start + light-cone sampling (Task 4.18) | 0.1 | not built yet |

Part 8's rerun is the baseline: `checkpoints.blogpost8b/`, `logs.blogpost8b/`.

Archive D's `checkpoints/` and `logs/` (e.g. `checkpoints.blogpost9d/`,
`logs.blogpost9d/`) before E starts fresh, or they're overwritten. That's how
C's logs were lost.

## Selection: the data gate and the log-sum score (`e887f15`)

- A step is eligible for "best" only if `l_sn_cover == 0` and
  $\chi^2/N \le 1 + 3\sqrt{2/N} \approx 1.103$: every ray reaches its source
  and the fit is within three standard deviations of $\chi^2/N = 1$.
- Eligible steps are ranked by $S = \sum_k \ln(1 + r_k)$, where $r_k$ is each
  physics term over its tolerance. 0 is perfect, about 3.5 is every term at
  tolerance, and each decade out adds about 2.3.

## Run C: the constant-cost floor (the "radical way")

- **The idea:** at every check (1000 steps), raise the EFE weight to at least
  $100/c^2$, where $c$ is the EMA of the EFE violation, so the violation always
  costs about 50. Pressure grows as the violation falls: $w = 1$ at
  $c = 10$, 100 at $c = 1$, the $10^4$ cap at $c = 0.1$.
- **What happened** (from the session record; the logs are gone):

  | step | $\chi^2/N$ | SN cover | EFE violation | EFE $w$ | EFE $\lambda$ |
  | --- | --- | --- | --- | --- | --- |
  | 3990 | 1.12 | 2.8e-5 | 1.39 | 6.5 | 31 |
  | 6000 | 3.53 | 3.1e-4 | 0.54 | 355 | 418 |
  | 9000 | 6.80 | 1.3e-3 | 0.25 | 1598 | 1362 |

  The weight went 0.2 at the first raise, 6.5 at 3000, 58 at 4000. The
  violation fell about 5× after step 4000, while the supernova fit went from
  nearly passing the gate to $\chi^2/N \approx 7$ and coverage regressed. No
  step passed the gate.
- **Mechanism:** under the Augmented Lagrangian, $\lambda$ grows by $w c$ at
  every check while $c > 0$ and never shrinks. With $w$ in the hundreds,
  $\lambda$ grew by about 400 per check, and the field-equation term
  overtook the supernova term within about 5000 steps: the same trade part 8's
  rerun made after step 48,000.
- **What it does not show:** that no metric fits the supernovae and satisfies
  the field equations. It shows the optimiser took the cheaper local move
  under that pressure.
- **Decision:** discarded (`git restore`, nothing committed). The observables
  stay the objective; everything else is a constraint.

## Run D: field equations at 0.1 from the start

- The only change from `e887f15`: EFE starts at weight 0.1, which is also its
  floor; C started at 0.01. A violation of about 10 at step 500 costs about 5
  there, a tenth of the supernova term.
- **D against part 8's rerun at the same steps** (`logs/` and
  `logs.blogpost8b/`):

  | step | EFE violation, rerun | EFE violation, D | $\chi^2/N$, rerun | $\chi^2/N$, D | energy, rerun | energy, D |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1000 | 24.7 | 15.5 | 3.86 | 3.57 | 0.41 | 0.52 |
  | 2000 | 27.4 | 9.19 | 2.09 | 0.78 | 0.15 | 0.12 |
  | 3000 | 8.45 | 4.63 | 0.62 | 0.63 | 0.10 | 0.052 |
  | 4000 | 6.51 | 3.15 | 0.64 | 0.54 | 0.051 | 0.025 |
  | 5000 | 4.45 | 2.29 | 0.54 | 0.51 | 0.028 | 0.014 |

  (Energy is `l_energy`; $\chi^2/N$ is `l_sn`.)
- **Stopped at step 5560** (2026-12-04), deliberately: it showed the 0.1
  start is safe for the supernova fit and lowers the field-equation and energy
  violations, and light-cone sampling changes the run anyway. At 5560: EFE
  violation 1.94, $\chi^2/N$ 0.50, $\Omega_m$ 0.261. Best checkpoint at step
  5470 ($S = 52.6$, $\chi^2/N$ 0.50, EFE $w$ still 0.1, $\lambda$ 3.5).
- **Not tested:** whether the late trade part 8's rerun made after step
  48,000 is avoided. One run of each, so seed-to-seed variation is unmeasured.
  The two runs share their seed and initialisation (identical step-0 terms).
- **Penalty events to 5000:** only decays, all at the floor (energy and the
  three CMB terms at 2000 and 3000, energy and expansion at 4000, expansion at
  5000). EFE has not bumped or decayed: its weight is still 0.1.
- **The loss step at 2000** (58.3 → 75.4) is the multiplier update: each
  $\lambda$ grows by $w c$ whether or not $w$ changes. EFE's share was about
  8 of the 17.

## Measurements to take on D's best checkpoint

Committed scripts, the same ones part 8 used, so the numbers compare directly:

- `python -m scripts.light_cone_reach <ckpt>`: sources outside the box by
  redshift, where sky rays leave the box, redshift at $t = -4$.
- `python -m scripts.efe_by_time <ckpt>`: violation by time, residual shares,
  the comoving energy split.
- `python -m scripts.observer_expansion <ckpt>`: H, $\Omega_m$, principal
  rates, sky spread, $\sigma/H$.
- Notebook figures, prefixed `lumpyspace9_`: loss, H/a/shear, maps, radial.
  A fresh D-against-rerun figure for the table above.

## Run E: light-cone sampling (Task 4.18)

- **Plan:** the ray tracer returns positions along each traced ray, and a
  subset joins the EFE and energy-condition points of the same step, as
  samples with no gradient through them. Coverage follows the cone out to the
  farthest supernova in the batch.
- **Success criterion:** every point a supernova ray passes through, out to
  its source, is sampled; along the rays $R_{\mu\nu}u^\mu u^\nu \ge 0$ and the
  EFE residual matches its level inside the box.
- **Design not agreed yet.** Open: how many ray points per step and how they
  are chosen; the cost against the current 1000-point batches.
- **Prediction to state before the run:** what we expect the farther
  supernovae's fit and the late-time residual to do once the metric they pass
  through is constrained.

## Open threads from part 8

- **Isotropy.** Part 8 compares the rerun's principal-rate spread with the 2%
  tolerance. The plan's isotropy measure (Task 4.17) is the RMS spread of the
  three axis rates over their mean, which is 1.3% for the rerun. The isotropy
  hinge isn't in the code, and whether the supernovae prefer the anisotropy to
  an isotropic expansion is unmeasured.
- **The CMB slice is not at last scattering.** Task 4.20 adds a constraint,
  after Task 4.18.
- **Vorticity**, mentioned in part 8 only inside the energy split.
