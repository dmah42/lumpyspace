---
title: "lumpyspace part 7: standing still"
date: 2026-11-20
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

## Turning the physics back up

At the end of my [last post](/blog/lumpyspace6/), I'd found that the spatial
weighting from [part 3](/blog/lumpyspace3/) had been turning the physics down.
Each point where we check the field equations costs
$\tfrac{1}{2} e^{-2W} L + W$, and the best weight there is
$W = \tfrac{1}{2}\ln L$. The energy condition's penalty sat inside that
weighting. Any multiple of $L$ leaves $\partial \ln L$ unchanged, so no
amount of weight or Lagrange multiplier on the energy condition reached the
metric.

The plan was two steps. First, move the energy condition's penalty outside the
weighting, next to the Cosmic Microwave Background (CMB) constraints. Then add
a band on the expansion rate at the observer.

The first step worked. It also showed that two things I'd built into the
project from the start were wrong: nothing fixed the overall size of
space, and the supernova distances assumed the universe was smooth. Fixing
those gave a model that fits the supernovae well, under honest distances, in a
universe that barely expands. That fit exposed a third mistake, in the energy
condition I wrote in [part 2](/blog/lumpyspace2/).

## The energy condition, outside the weighting

Part 6 made a prediction: with the energy condition out of the weighting, $L$
at each point is the field-equation residual alone, so $W$ should fall below
zero straight away and weight the field equations up.

It did. $W$ was negative everywhere by step 30. At the best checkpoint, step
9719, it was between $-7.0$ and $-5.5$ across space and time, and $e^{2W}$
matched the logged field-equation residual.

![Loss, residuals and matter density over the run](lumpyspace7_wec_loss.png)

The energy condition now responds to its own pressure. Its violation fell from
0.6 to 0.026 by step 5240 at its starting weight of 10. After the scheduler's
first bump, to 50 at step 8000, it fell to $2 \times 10^{-4}$ within 750 steps.
The field-equation residual fell steadily up to the best step, with no spikes.
The supernova fit held at a $\chi^2/N$ between 0.47 and 0.51 from step 3500
onwards.

![Expansion rates, scale factors and shear along the observer's line](lumpyspace7_wec_hubble_shear.png)

The expansion rate didn't follow. $H$ at the observer today rose slowly, to
0.0325 in code units at the best step: 14% of 70 km s⁻¹ Mpc⁻¹, against 39% at
the part-6 best.

After step 10,000 the shear and homogeneity constraints reached the
scheduler's cap without their violations falling. Their penalties took over
the loss, the supernova fit went from 0.49 to between 2 and 4, and there was no
new best.

## Space was shrinking

The scale factor at the observer, $a = (\det h)^{1/6}$ with $h$ the spatial
metric, should be about 1 today. It was 0.73 at the part-5 best and 0.41 at
the part-6 best. In this run it fell from 0.47 at step 5129 to 0.26 at the best
step.

The curvature at the observer grew as $a$ shrank. The Ricci scalar there went
from about 70 to about 240. But $R\,a^2$ stayed between 15 and 17 the whole
time: the same curved region, drawn smaller.

Nothing in the model fixed the overall size of space. Multiply every proper
length by a constant $c$, using $g \to SgS$ with
$S = \mathrm{diag}(1, c, c, c)$, and the expansion rate, the shear fraction
and the contraction fraction don't change. So I took the checkpoint at step
9390, rescaled it, and evaluated every term of the loss at that checkpoint's
multipliers and weights. The two EFE columns are the Einstein Field Equation
(EFE) residual as trained, and without the training's weighting. SN is the
supernova $\chi^2/N$:

| $c$  | logged EFE           | unweighted EFE | SN   | total   |
| ---- | -------------------- | -------------- | ---- | ------- |
| 0.8  | $4.5 \times 10^{-7}$ | 75.6           | 0.81 | $-2.89$ |
| 1.0  | $2.6 \times 10^{-6}$ | 30.0           | 0.71 | $-2.55$ |
| 1.25 | $1.6 \times 10^{-5}$ | 12.5           | 1.93 | $-0.30$ |

The field-equation residual is trained multiplied by $\det g_{ij}$, a weighting
from part 3 meant to balance early and late times. That factor scales as $c^6$,
so the trained number scales as $c^8$, while the residual itself scales as
$c^{-4}$. Shrinking space improved the number we trained on and made the
field equations worse. The homogeneity term also falls as space shrinks. The
supernovae push back, but the total is still lower at $c = 0.8$.

Shrinking also broke two things that assumed $a = 1$ at the observer:

- **The matter density.** $\kappa\rho_0$ is the density where $\det h = 1$.
  The local density is $\kappa\rho_0 / a^3$, which at the observer was 52
  times the observed total matter density.
- **The supernova distances,** which brings me to the second problem.

## Distances that assumed the answer

The ray tracer traces light back from the observer to each supernova through
the network's metric. It got the path right, and then computed the luminosity
distance as $(1 + z)$ times the coordinate radius. That's the formula for a
flat, smooth universe with $a_0 = 1$.

In a lumpy universe, the luminosity distance comes from how a bundle of light
rays is focused and sheared on its way to us: the Sachs optical equations. The
coordinate radius contains none of that. It also can't see the overall scale
of space, which is exactly what the model had been changing.

So I rescored the best checkpoint with the area distance $d_A$ computed from
the ray bundle, and $d_L = (1 + z)^2 d_A$. The fit went from a $\chi^2/N$ of
0.49 to 204. The predicted distance moduli were off by a median of $-3.0$
magnitudes, close to constant at every redshift, and
$5 \log_{10} a_0 = 5 \log_{10} 0.262 = -2.9$.

So the model had shrunk space at the observer by a factor of four, and the distance formula couldn't see it. Measured properly, every
supernova in that universe would look about 16 times brighter than it does.

## Two fixes

**The scale of space is now a convention, built into the metric.** The
network's output is rescaled on every call so that $\det h = 1$ at the
observer today. One coordinate unit is then exactly 1 Gpc of proper length at
the observer, and $\kappa\rho_0$ is the observer's density. It's built into the
parameterisation, the same way the Lorentzian signature is, so that nothing in
the loss can negotiate with it.

**Distances come from the ray bundle.** Two deviation vectors travel with each
ray and track how the bundle spreads, which gives $d_A$, and
$d_L = (1 + z)^2 d_A$. The redshift is measured by observers moving with the
matter, with every component of the metric included.

The second fix is expensive. The deviation vectors evolve under the geodesic
equation linearised about the ray, which needs second derivatives of the
network at every step of the integrator, and training differentiates back
through all of it. The integrator also takes smaller steps where the curvature
is strong. Training now runs at a fraction of its old speed.

## A universe that stands still

The run with both fixes went for about 8,000 steps. Everything below comes from
its best checkpoint, at step 5631.

![Loss, residuals and matter density over the run](lumpyspace7_bundle_loss.png)

The supernova fit is genuine for the first time: $\chi^2/N = 0.46$, under the
bundle distances, with almost every ray reaching its supernova. The CMB
constraints held at the boundary: contraction at zero, and shear and
homogeneity falling.

And the universe isn't expanding.

![Expansion rates, scale factors and shear along the observer's line](lumpyspace7_bundle_hubble_shear.png)

$H$ at the observer today is 0.0008 in code units, 0.3% of the observed rate.
Over the whole history from $t = -4$ to today, the mean scale factor grows by
1.4%. Today, $H$ is below 4% of $H_0$ everywhere in the box.

![Shear, curvature, contraction, spatial weight, expansion and lapse today](lumpyspace7_bundle_maps_t1.png)

So where does the redshift come from? The bottom row of that figure: the lapse,
$N = \sqrt{-g_{00}}$, which is the rate at which a clock at rest ticks per unit
of coordinate time. In a static universe, light from a source arrives with

$$1 + z = \frac{N_{obs}}{N_{src}}$$

The lapse peaks at the observer and falls away in every direction.

![Expansion rate and lapse against distance from the observer, today](lumpyspace7_bundle_radial.png)

The right-hand panel shows the lapse along 64 directions from the observer. The
dashed line is the lapse profile that would produce $z = H_0 r$ on its own. The
model's profile follows it closely: a little shallower inside 0.2 Gpc, a
little steeper beyond.

Put together: the network's universe barely expands. Clocks tick
fastest at the observer and progressively slower with distance in every
direction, so light from every supernova arrives redshifted by the ratio of
the two clock rates. That gravitational redshift accounts for the supernova
data, and expansion contributes almost nothing.

Part 5 found the same kind of solution, a lapse centred on the observer, when
the distances were still coordinate distances. With the scale fixed and
distances measured properly, the network went back to it.

## What holds the peak up

A peak in the lapse needs a source. In a static metric, the lapse obeys

$$D^2 N = N\, R_{\mu\nu} u^\mu u^\nu$$

where $D^2$ is the Laplacian in the spatial metric and $u$ is the 4-velocity of
the matter at rest. At a maximum of $N$, $D^2 N$ is negative, so
$R_{\mu\nu} u^\mu u^\nu$ has to be negative there.

That's the same term that appeared in Raychaudhuri's equation in part 6, where
it controls whether matter's expansion decelerates. For dust that satisfies the
field equations, $R_{\mu\nu} u^\mu u^\nu = \tfrac{1}{2}\kappa\rho$, which is
never negative. Ordinary matter can't hold a lapse peak up.

So I measured what the geometry is actually carrying. Wherever the field
equations don't hold exactly, the curvature defines an effective stress-energy,
$G_{\mu\nu}/\kappa$. For observers at rest, with $\rho$ its density and $p$ its
mean pressure:

- $G_{\mu\nu} u^\mu u^\nu = \kappa\rho$
- $R_{\mu\nu} u^\mu u^\nu = \tfrac{\kappa}{2}(\rho + 3p)$, the strong energy
  condition
- $R = \kappa(\rho - 3p)$

At the observer, at the best checkpoint:

| quantity                  | value  |
| ------------------------- | ------ |
| $R$                       | 14.9   |
| $R_{\mu\nu} u^\mu u^\nu$  | $-7.4$ |
| $\kappa\rho$              | 0.045  |
| $\kappa p$                | $-4.9$ |

The density is positive and close to the model's own matter density. The
pressure is negative, and about a hundred times larger than the density. For
comparison, a cosmological constant has a pressure equal to minus its density.

To hold the clock rates in that pattern, the matter at the observer needs a
tension a hundred times its energy density. No known matter has that. The network has built its own exotic stress, centred on the
observer, and used it to fit the supernovae without expanding.

## Why the energy condition couldn't see it

The energy condition this project has used since part 2 is $R \ge 0$. I
derived it from the trace of the field equations for dust: $T = -\rho$, so
$R = \kappa\rho$, and $\rho \ge 0$ becomes $R \ge 0$.

**That step assumes the field equations hold.** Where they don't, $R$ is
$\kappa(\rho - 3p)$, and a negative pressure makes $R$ _larger_. The tension
holding up the lapse peak raises $R$ to 14.9 and passes the check easily.

Over random points across the whole box at the best checkpoint:

- $R < 0$ at 11.5% of points;
- the strong condition fails at 87.6%;
- the two fail on almost entirely different points: the strong condition
  fails with $R \ge 0$ at 87.0%, and $R < 0$ with the strong condition
  satisfied at 10.5%.

So $R \ge 0$ was checking for one kind of violation while the solution was
built on another. That was my oversight in part 2, and every run since has
carried it.

## The matter density follows the geometry

The bottom panel of the loss chart shows something that looked like good
news. The matter density sat at its ceiling, the observed total matter, until
about step 3700. Then it fell to 0.020, less than half the ceiling, by the best
step. It rose back to the ceiling later and fell to 0.020 again.

The supernovae have no direct say in it. $\kappa\rho_0$ appears in the loss in
one place: as the dust density that the field equations compare with the
curvature. The supernovae only see the metric. So $\kappa\rho_0$ drifts towards
whatever density the geometry is carrying, and in this solution that's the
effective density measured above: 0.045 at the observer, and negative at a
quarter of the points in the box. A falling matter density would mean something in a universe
that expands at the observed rate and satisfies the energy conditions. Here
it's a property of the static solution.

## Raising the price

At step 6000 the scheduler raised the energy condition's weight from 10 to 50,
and the shear and homogeneity weights from 100 to 500. The loss jumped from
about 6 to a peak of 131, and the supernova fit went from 0.46 to 2.2. By step
8000 it had recovered to 0.87, with no new best.

The geometry didn't change character. At step 6914 the curvature at the
observer had grown to $R = 34.2$, with $R_{\mu\nu} u^\mu u^\nu = -16.9$ and
$\kappa p = -11.3$. Pushing harder on $R \ge 0$ made the run worse and made the
exotic stress larger, because $R \ge 0$ doesn't measure it.

## The energy conditions of the matter

The energy condition now tests what dust actually satisfies, for the matter at
rest. At each point where we check the field equations, the violation is

$$c = \max(0, -R_{\mu\nu} u^\mu u^\nu) + \max(0, -R)$$

The first term is the strong energy condition. It forbids the lapse peak, and
it forbids any stress that accelerates the expansion of the matter. The second
keeps the points that $R \ge 0$ was already catching and the first term misses.
Both are zero for dust that satisfies the field equations. The constraint
keeps its Lagrange multiplier and its place outside the spatial weighting.
Its starting weight goes up from 10 to 100, the weight the CMB constraints
start at. Early in training the violation is about 1, and the lapse peak forms
in the first hundred steps, while the supernova term is falling from about 30.
At a weight of 10, the violation cost about 5 over that stretch.

I tested it on three spacetimes with known answers:

- **Einstein–de Sitter dust**, $a = t^{2/3}$: no violation.
- **De Sitter**, $a = e^{Ht}$: $R = 12H^2$ passes the old check, and
  $R_{\mu\nu} u^\mu u^\nu = -3H^2$ gives a violation of $3H^2$.
- **A static lapse peak**, $N = e^{-kr^2}$: $R = 12k$ at the centre passes the
  old check, and $R_{\mu\nu} u^\mu u^\nu = -6k$ gives a violation of $6k$.

The second test matters. A cosmological constant violates the strong energy
condition, so this constraint forbids the model from building one out of
geometry. That's the point: the question this project asks is whether matter
and inhomogeneity alone can produce what we observe, and the energy condition
now holds the model to matter.

One gap remains. A stress with a different pressure in each direction can
violate the null energy condition along some directions while passing both
terms. That was 1.2% of points at step 5631. The field-equation residual is
what measures that kind of stress.

### Why this comes before the expansion band

Part 6 ended with a plan for a band on $H$ at the observer. The energy
condition goes first. If forbidding the exotic stress is enough to make the
network expand, the expansion comes from the physics, and the band only has to
confirm it. If the network still won't expand, the band goes in, and the energy
condition stops it meeting the band with another stress.

## Where the physics gets checked

The first run with the new energy condition built the lapse peak again, within
the first hundred steps. By step 1896, its best checkpoint, the strong condition
failed at the observer by as much as before: $R_{\mu\nu} u^\mu u^\nu = -8.5$.
The matter there now had a negative energy density, $\kappa\rho = -4.9$, as
well as a tension.

Raychaudhuri's equation splits that number into its sources: the acceleration
of the matter at rest, which is the lapse gradient, and the expansion, shear
and rotation of the matter. At the observer, the lapse peak supplies $-8.46$
and the other terms together about $0.03$. Nothing else is holding it up.

Across the rest of the box the new condition was working. The strong condition
failed at 58% of points, against 88% in the previous run, and the mean
violation matched the logged loss.

The problem is where the physics gets checked. Each step evaluates the field
equations and the energy condition at 1000 random points, spread uniformly
over the box and over time. Within 0.2 Gpc of the observer at late times, that
comes to one or two points per step. Every supernova ray starts there, so the
supernova fit uses that region on every step, and the physics almost never
sees it. Part 6 found the same thing for the curvature lump at the observer.

So the next run adds 200 points per step around the observer, for the last
stretch of time ($z \le 0.25$), out to 0.5 Gpc. Their distance from the
observer is drawn uniformly, which packs them most densely at the centre:
about 80 of the 200 land within 0.2 Gpc. The 1000 points across the box stay.
The better version samples along the past light cone itself, so the
supernovae and the field equations are judged on the same points of
spacetime. That comes later.

## The energy conditions, enforced

> **TODO: results of the run with the observer sampling.** Fill in from its
> best checkpoint:
>
> - the loss chart, with `l_energy` and its penalty events;
> - $H/H_0$ at the observer, and $H(t)$ along the observer's line;
> - the lapse profile: whether the peak at the observer is gone;
> - the supernova fit under bundle distances, and what replaced the
>   gravitational redshift;
> - $\kappa\rho_0$ and $\Omega_m$;
> - the strong-condition violation across the box, and the null-condition gap;
> - the plain interpretation of the universe this run built.

## What's next

> **TODO:** depends on the results above. If $H$ reached the observed band,
> the question becomes what supplies the 71% of $3H^2$ that matter can't. If
> it didn't, the expansion band from part 6 goes in next.
