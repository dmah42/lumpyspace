---
title: "lumpyspace part 8: a void nobody asked for"
date: 2026-11-28
draft: true
tags:
  [
    "machine learning",
    "neural networks",
    "physics",
    "cosmology",
    "general relativity",
    "jax",
    "siren"
  ]
---

## The field equations get a price

At the end of my [last post](/blog/lumpyspace7/), every condition in the loss
had a Lagrange multiplier and a scheduler behind it except one: the field
equations themselves. They sat on a fixed weight inside the spatial weighting,
where doubling the residual at a point cost about 0.35. Every other price went
up, so that's where the network spent. By the end of that run, the residual
was 24 times the local matter density.

So the field equations became a constraint like the others. At each point where
we check them, the violation is

$$c = \max\left(0,\ \frac{\left\| G^\mu{}_\nu - \kappa T^\mu{}_\nu \right\|_{rms}}{\kappa\rho} - 0.01\right)$$

the root-mean-square residual over its 16 components, measured against the
local matter term, with the selection score's 1% as the tolerance. Its penalty
sits outside the spatial weighting, next to the energy condition's, so its
price reaches the metric. It starts cheap, at a weight of 0.01, to leave the
early exploration free, and the multiplier and the scheduler firm it up from
there. The $\det g_{ij}$ factor from [part 3](/blog/lumpyspace3/) came off the
trained residual as well: with the scale of space fixed at the observer, all it
did was discount early times.

The CMB boundary slice also got denser: 1000 points per step, the same spatial
density as the rest of the box.

Part 7 ended with a prediction. Dust that satisfies the field equations falls
freely, so with the field equations enforced, the lapse peak at the observer
has to go, and the redshift has to come from expansion or from real lumps of
matter. If the lapse peak survived, I'd got something wrong.

Everything below comes from the run's best checkpoint, at step 7161.

## It expands

![Loss, residuals and matter density over the run](lumpyspace8_loss.png)

The field equations gave ground slowly. The mean violation was 11.7 at step
1000 and 13.8 at step 3000, then fell to 5.3 by step 5700 and 3.6 by the best
step. As a root-mean-square over the points, the residual is now 5.2 times the
local density, against 24 at the end of part 7. The scheduler raised the
constraint's weight once, to 0.05 at step 2000, and the multiplier did the
rest.

The energy condition came along with it. Its violation fell from 0.64 at step
1000 to 0.013 at the best step, against 0.14 at the end of part 7. The matter
density reached its ceiling, the observed total matter, within the first 150
steps and stayed there. The supernova fit settled at $\chi^2/N = 0.51$.

And then there's the expansion rate.

![Expansion rates, scale factors and shear along the observer's line](lumpyspace8_hubble_shear.png)

The run logs $\Omega_m = \kappa\rho_0 / 3H^2$ at the observer, and with the
density at its ceiling, that gives $H$ directly. It was 2% of 70 km s⁻¹ Mpc⁻¹
at step 1000, 27% at step 3000, 97% at step 5700, and 110% at the best step.

**$H$ at the observer today is 77 km s⁻¹ Mpc⁻¹.**

The supernova distances we train on are calibrated against Cepheids by the
SH0ES team, and they put the local rate at 73. Back in part 6 I planned a
constraint holding $H$ at the observer between 60 and 80. We never added it,
and the model landed inside the band on its own. $\Omega_m$ there is 0.23.

I did not expect that.

## The lapse peak is gone

![Expansion rate and lapse against distance from the observer, today](lumpyspace8_radial.png)

The right-hand panel is the one I'd been dreading. It shows the lapse,
$\ln(N/N_{obs})$, along 64 directions from the observer, today. The dashed line
is the lapse profile that would produce $z = H_0 r$ from clock rates alone. In
every run of part 7, the model followed it.

Not anymore. The median is flat: out to 0.3 Gpc, distant clocks tick at the
observer's rate to within about 0.1%, and the median rises to only +1.2% by
0.6 Gpc.
On average, the redshift now comes from expansion. The prediction held.

## Faster here, slower there

The left-hand panel is the surprise.

In a smooth Friedmann universe, $H$ is the same everywhere at a given time, so
this would be a flat line. Here, the median expansion rate is 1.10 $H_0$ at the
observer, 1.07 at 0.12 Gpc (a supernova at $z = 0.03$), 0.81 at 0.42 Gpc
($z = 0.1$) and about 0.6 at 0.6 Gpc. Along the observer's line, $H$ also
rises with time, levelling off just before today: it was lower in the past
than it is now.

So how does that fit the supernovae without dark energy?

Near us, distance and redshift follow the local expansion rate: $z \approx H d$.
A supernova sitting in a region that expands more slowly has to be further away
to show the same redshift, so it looks fainter than it would in a universe
expanding everywhere at our rate. That extra faintness at large distances is
exactly what the supernovae show, and it's what dark energy was introduced to
explain.

Put plainly: the observer sits in a region expanding at the locally measured
rate, about a quarter faster than regions 0.4 Gpc away at the same moment,
and its clocks tick at the average rate of its surroundings. Distant
supernovae sit in slower-expanding space, and their extra faintness comes from
that.

This is a known idea. It's the "local void" or "Hubble bubble": we live in an
underdense region, which expands faster than the denser universe around it.
Void models built on the Lemaître–Tolman–Bondi solutions, exact
inhomogeneous dust solutions of the field equations, were a serious candidate
for explaining the supernova data without $\Lambda$ through the 2000s.

Nobody told the network about voids. It was given the field equations for dust,
the supernovae, and a smooth early universe, with no assumption of homogeneity
or isotropy at all, and it found one.

## Haven't voids been ruled out?

That was my first reaction. Then I looked at what the constraints assume.

The local-void test I knew best is
[Kenworthy, Scolnic & Riess (2019)](https://arxiv.org/abs/1901.08681). With
1295 supernovae from Pantheon, Foundation and the Carnegie Supernova Project,
they found no change in the Hubble constant across $0.023 < z < 0.15$, and
ruled out local underdensities deeper than 20% at 4–5σ. But their analysis is
set in a Friedmann background with linear perturbations:
distances come from the Friedmann expansion of $d_L(z)$ in $H_0$, $q_0$ and
$j_0$, peculiar velocities are corrected with a density field through linear
perturbation theory, and a void is a shift in $H_0$ against that background.

What they test is the shape of the supernova Hubble diagram. The network fits
that same Hubble diagram, supernova by supernova, so it agrees by construction
with whatever shape they found. Their conclusion that there's no void comes
from reading the diagram through a Friedmann universe. In this spacetime, the
faster expansion here is offset along the light cone by the expansion changing
with time, by clock rates and by anisotropy.

That matters because of where the left-hand panel is drawn. It shows the
universe _now_ at every radius. Light from a supernova at $z = 0.1$ left it
around $t \approx 0.6$, so the supernovae see the past light cone, never this
slice. Near the observer the two are close together. Further out, the slice is
increasingly where no data reaches, and only the physics shapes it.

The constraints on Gpc-scale voids have their own assumptions.
[Moss, Zibin & Scott (2011)](https://arxiv.org/abs/1007.3725) combined the CMB,
baryon acoustic oscillations and supernovae, and
[Zhang & Stebbins (2011)](https://arxiv.org/abs/1009.3967) used the kinetic
Sunyaev–Zel'dovich effect. Both assume a spherically symmetric void with us
at or near its centre, embedded in a homogeneous universe. This model's
universe has no centre of symmetry, and the observer isn't at a special point
of it.

The physics behind the kinetic Sunyaev–Zel'dovich argument is general, though.
Distant matter moving relative to the CMB scatters its photons, and in a void
universe it moves a lot. Whether that rules this geometry out is a
calculation in this spacetime. It doesn't follow from the published bounds.

## Why I'm pleased

The maps today show something else that real gravity does.

![Shear, curvature, contraction, spatial weight, expansion and lapse today](lumpyspace8_maps_t1.png)

Look at the shear in the top row and the lapse in the bottom row. In each of the
three planes, the shear peaks where the lapse is lowest. A low lapse is a slow
clock, which marks a potential well. Anisotropic deformation concentrated in
the potential wells is what overdense regions do as they collapse, flattening
into sheets and filaments.

At the CMB boundary, the shear is below $10^{-6}$ everywhere, as the boundary
constraints require.

![The same maps at the CMB boundary, t = −4](lumpyspace8_maps_t-4.png)

So: given general relativity for dust and the supernovae, and no symmetry, the
network converged on the standard way to fit supernova dimming without $\Lambda$,
and the structure inside it behaves like gravitating matter. An unconstrained
method finding known physics is evidence that it finds physics, and not
artefacts of the method.

## What it isn't, yet

That's the good news. Here's what stops me calling it a result about the
universe.

**The field equations don't hold yet.** The residual is 5.2 times the local
density, and the curvature shows it: for dust, the trace of the field equations
gives $R = \kappa\rho$, and $\kappa\rho_0$ is 0.047, but $R$ today reaches 10 to
14. The expansion history shows it too. For dust that obeys the field
equations, falls freely and doesn't rotate, Raychaudhuri's equation gives
$\dot{H} \le -H^2$: the expansion of matter can only slow. Along the observer's
line, $H$ rises almost the whole way, from about 2% of today's value at
$t = -4$. Some of the fit is still leaning on the gap.

**The universe has barely grown.** The mean scale factor along the observer's
line goes from 0.69 at $t = -4$ to 1 today: 45% growth over the whole
history. The coordinates were laid out assuming $t = -4$ is $z \approx 1000$.
Expansion along the observer's line can't supply redshifts above about 0.45,
and 246 of the supernovae are further than that. I haven't yet measured where
their redshift comes from.

**Clock rates still vary far too much.** The median lapse is flat, but the
spread around it isn't small. At 0.12 Gpc the 10th–90th percentile band is
$\pm 0.03$, which at $z = 0.03$ is as large as the whole redshift: about 9,000
km s⁻¹, against peculiar velocities of a few hundred. At 0.6 Gpc it's
$\pm 0.1$. The gravitational potentials of real large-scale structure are
around $10^{-5}$. The lapse depends on how spacetime is sliced into moments
of time, so this isn't directly a gravitational redshift, but it's thousands of
times beyond the perturbations we see, in any slicing.

**The expansion isn't isotropic.** Today at the observer, $H_x = 0.23$,
$H_y = 0.29$ and $H_z = 0.25$ in code units, a spread of about 10%. For any
spacetime, the Hubble diagram of nearby sources is
$cz \approx d\,(\theta/3 + \sigma_{ij} n^i n^j)$ at the observer (Kristian &
Sachs, 1966), so that shear would
show up as a 10% quadrupole on the sky. Surveys of the local universe find the
expansion isotropic to 1–2%.

**Some supernovae dropped out.** The mean shortfall in reached redshift rose
from 0.002 at step 5700 to 0.032 by step 6700: some rays stopped short of their
supernovae. The fit counts an unreached supernova as zero in the $\chi^2$ and
keeps it in the denominator, so 0.51 flatters the fit a little.

**There are still priors.** No symmetry is assumed, but the model does assume
dust as the only matter, the coordinate box and the observer's place in it, a
shear-free and homogeneous universe at $t = -4$, and the network's preference
for smooth functions. That's a lot less than Friedmann, and it needs saying
every time the result does.

## What's next

The expansion band from part 6 would sit at exactly zero today, so the
supernovae and the physics have done its job. But $H$ hasn't settled: it was
97% of 70 km s⁻¹ Mpc⁻¹ at step 5700, 110% at the best step and 112% by step
7400, and the band's upper edge is 114%. I'll be watching where it stops. The isotropy check that was meant to go in with the band is a different
story: at 10%, the observer fails its 2% tolerance five times over.

None of this counts until the field equations hold. If the void survives that,
the next question is whether this spacetime survives the observations that sank
void models, computed in this spacetime and not borrowed from a Friedmann one.

<!-- NOTES FOR THE REST OF THE POST. Not prose yet; more to discuss. -->

## Notes: the run ended in a NaN

- The run above ended at step 7401: a non-finite gradient. The failure capture
  saved the step's inputs, and replaying it found two bugs in the ray tracer,
  both in place for the whole run.
- **The first step was too long.** The solver started every ray with a step
  of 1 in affine parameter. In this geometry some rays reach their source
  within 0.17, so the first trial steps landed past the point where the ray
  diverges. The solver rejected them, but their non-finite values still
  reached the gradient. That was the NaN. The solver now picks its own first
  step from the ray's equations at the observer.
- **Short rays were misread.** Distance and reached redshift were read from
  50 states saved at fixed spacing, 0.2 apart in affine parameter, and
  interpolated between them. A ray that reached its source inside the first
  interval had only the observer saved, so it was reported unreached at
  $z = 0$ after passing its target. Every ray's distance was also an
  interpolation between saved states, not the distance at its source.
- **The fix:** each ray now stops exactly at its source redshift, found by
  root-finding along the ray, or at the edge of the domain if it never gets
  there.
- **Effect on the numbers above:** on the step 7401 model, the old tracer gave
  $\chi^2/N = 0.49$ with a coverage shortfall; the corrected tracer gives
  $\chi^2/N = 2.74$, with every ray reaching its source. The "settled at
  0.51" fit and the "some supernovae dropped out" section were artefacts of
  the tracer. The void, the lapse and the expansion rate came from the same
  model, so treat them as provisional too.
- So it wasn't as good a result as it looked. We restarted from scratch with
  the corrected tracer.

## Notes: the rerun

Same settings, corrected tracer, from scratch. 56,660 steps. Figures are from
the best checkpoint by selection score, step 32,812, unless stated.

![Loss, residuals and matter density over the rerun](lumpyspace8_rerun_loss.png)

- **Coverage:** from about step 5000 to 48,000 the shortfall was zero most of
  the time, with brief lapses (one ray short at step 29,960; spikes near
  33,000, 36,500, 37,500 and 40,000).
- **Supernova fit at the best step:** $\chi^2/N = 0.47$.
- **Matter density:** at its ceiling, the observed total matter, from step
  ~200 to the end, as before.
- **Field equations:** the mean violation fell steadily: 27 at step 2000, 8.5
  at 3000, 2.1 at 10,000, 0.8 at 20,000, 0.32 at the best step, 0.04 at the
  end. The scheduler raised the constraint's weight rarely while it kept
  improving (2000, 21,000, 23,000, 26,000), then at 33,000, 38,000, 46,000,
  48,000 and 52,000, to 9,766 by the end.
- **After ~48,000 the fit gave way:** $\chi^2/N$ rose from 0.58 to 1.64 by
  the end, rays started falling short of their sources again, and the CMB
  shear and homogeneity violations rose 4–7×. The field-equation violation
  kept falling, to 4% of the local density, four times the 1% target.

![Expansion rates, scale factors and shear along the observer's line](lumpyspace8_rerun_hubble_shear.png)

![Expansion rate and lapse against distance from the observer, today](lumpyspace8_rerun_radial.png)

- **No local void.** Median $H/H_0$ is 1.05 at 0.04 Gpc ($z = 0.01$), 1.06 at
  0.12 Gpc and 1.08 at 0.42 Gpc ($z = 0.1$): flat to rising gently outward.
- **The lapse is flat:** median $\ln(N/N_{obs})$ within $10^{-4}$ of zero out
  to $z = 0.03$, and $-1.3 \times 10^{-3}$ at $z = 0.1$. The redshift comes
  from expansion.
- **$H$ at the observer** is about 1.05 $H_0$, roughly 74 km s⁻¹ Mpc⁻¹: what
  the low-redshift supernovae require of any model that fits them.
- **The early universe stands nearly still.** $H$ is about 0.004 in code
  units before $t = -2$, and climbs to about $H_0$ only after $t \approx -1$.
  The mean scale factor along the observer's line goes from 0.70 at $t = -4$
  to 1 today.
- **Strongly anisotropic.** $a_y/a_z = 1.34$ today. Shear along the
  observer's line is near zero before $t = -1.5$, peaks at $\sigma^2 = 0.011$
  at $t = 0$, and falls back to near zero today.

![Maps today](lumpyspace8_rerun_maps_t1.png)

![Maps at t = 0](lumpyspace8_rerun_maps_t0.png)

![Maps at the CMB boundary, t = −4](lumpyspace8_rerun_maps_t-4.png)

- **A Gpc-scale gradient in place of the void.** Today $H/H_0$ runs from about
  0.2–0.4 on the $+x$ side of the box to 1.5–1.95 towards $(-x, +z)$, with the
  observer near 1. The lapse runs across the box the same way, lowest where
  $H$ is highest. The supernovae see this as direction dependence: the
  10th–90th percentile band in the radial plot opens to about 0.5–2 $H_0$ by
  0.6 Gpc.
- **Shear is large late.** At $t = 0$, $\sigma^2$ reaches 0.025 on the $-x$
  side, where $H$ is 1.1–1.3 $H_0$ ($H^2 \approx 0.07$–0.09 in code units):
  $\sigma/H \approx 0.5$–0.6. Today it's in blobs of 0.002–0.005, roughly
  $\sigma/H \approx 0.2$–0.5 (read off the maps by eye). At $t = -4$ it's
  below $10^{-7}$, as the CMB constraints require. Nothing in the loss limits
  shear between the CMB slice and today, except through the field equations.
- **Late shear needs inhomogeneity.** For homogeneous anisotropic dust
  (Bianchi I), shear decays as $a^{-3}$. Shear that grows late is sourced by
  the tidal field of inhomogeneities, the electric part of the Weyl tensor.
- **Spatial weight $W$ is deeply negative around the observer** (−4.9, against
  −0.5 to −1.5 at the box edges). $W$ settles at $\frac{1}{2}\ln$ of the local
  field-equation residual, so this says the field equations hold about
  1000–7000 times better (in squared residual) near the observer than at the
  edges. The Ricci scalar agrees: dust needs $R = \kappa\rho \approx 0.06$
  today; the centre is near that, the corners reach 1.4–1.9.

## Notes: where the field equations fail (step 29,960)

Binned by coordinate time, with the residual split into components:

- **Late times dominate.** Mean violation 0.12–0.23 for $t < -1$, rising to
  0.86 at $t \approx 0.4$ and 1.7 at $t \approx 0.9$.
- **Late: the expansion outruns the matter.** Friedmann's equation for dust
  needs $3H^2/\kappa\rho = 1$; near today the median is 2.6. With the density
  at its ceiling, the expansion the supernovae need has nothing in the matter
  to drive it. About 40% of the squared residual there is the energy (00)
  component and about 35% the time-space (momentum) components.
- **Early: the matter has no expansion.** $3H^2/\kappa\rho \approx 0$ for
  $t < -2$, a smaller residual (about 0.2) because the miss is in one
  component of sixteen.
- **Between 25,910 and 29,960** the violation fell 14–24% in every bin from
  $t = -1.25$ on, while the late-time median $3H^2/\kappa\rho$ stayed at 2.5–2.6: the
  energy equation was being balanced by other terms (spatial curvature or
  shear, by GR's energy constraint), not by slower expansion. Not yet
  measured which.

## Notes: open questions

- **Loss and score both climb from ~32,000** while the field-equation and
  energy violations fall, and $\chi^2/N$ rises only slowly until ~48,000.
  The loss uses multipliers and weights that rise during the run, so loss
  values at different steps aren't directly comparable. The selection score
  is dominated (~98%) by the CMB shear term. To check: how the score weighs
  the terms against each other.
- **What redshift does the $t = -4$ slice have in this spacetime?** The CMB
  constraints are imposed there as if it were last scattering. With $H \approx
  0$ before $t \approx -1.5$, it may sit at a modest redshift. Not measured.
- **How much of the late expansion does shear carry, how much negative
  spatial curvature, and how much is unbalanced residual?** Needs GR's energy
  constraint split into its terms.
