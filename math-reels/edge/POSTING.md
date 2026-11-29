# Posting kit — *Every pixel is an AI. The edge of learning is a fractal.* (gradient descent, dark theme, no narration, 30 s)

## Files

* Reel: `output/edge_reel.mp4` — 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the zoom runs
  straight through the loop point.
* Cover: `output/cover.png` — "The edge of learning is a fractal." over the spiral at ×9,397, with A (blue) and B (red)
  on neighbouring bands.
* Computation: `esim.py` (69,984,000 training runs, about 35 minutes on 4 cores; `python build.py <workdir>` runs
  everything).

## What's on screen (all of it is computed)

The setup is the single-training-example condition of Jascha Sohl-Dickstein's 2024 paper *The boundary of neural
network trainability is fractal*, rebuilt from scratch: one hidden layer of 16 tanh units (mean-field
parameterisation), 272 weights, one training example (target answer −1.3921), plain full-batch gradient descent
for 500 steps, w → w − η∇L, with one step size for each layer: η₁ for the input layer, η₂ for the output layer.
Everything (weights, input, target) is drawn once with numpy seed 1 and is the same for every run; only η₁ and η₂
change.

* **Two AIs.** A: η₁ = 33.066514. B: η₁ = 33.058963 (0.023% smaller). Both: η₂ = 16.347951. Their answers agree
  to two decimal places for the first 20 steps. A settles within 0.0001 of the right answer from step 146 and ends with its
  loss at 1.9 × 10⁻³⁰ of where it started. B swings wider and wider (±1,350 by the end) and blows up at step 282 (its
  loss passes a million times its starting value). The chart's step axis is logarithmic.
* **The map.** One training run per pixel: η₁ from 10⁻³ to 10⁶ left to right, η₂ from 10⁻³ to 10⁶ bottom to top, on
  log scales. Blue: it learned (the mean of its last 20 losses is below its starting loss, the paper's test). Red: it
  blew up. Brightness shows how long it struggled. In the full view 51.8% blew up.
* **The zoom.** Into the edge, to ×12,417 (about 4 decades), where blue and red wind into spirals. A and B are 0.023%
  apart and land on neighbouring bands of opposite colour.
* **AIs trained:** 15 maps of 2,160 × 2,160 runs each = 69,984,000. The counter adds each map as the zoom starts
  using it.

## Honesty notes

* Each map is 2,160 × 2,160 runs, shown 960 pixels wide, so each pixel on screen blends a few runs (about 5 at the
  start of each zoom level, about 1 at the end). Nothing is painted in between: every colour comes from real runs.
* Speed-up, checked: with one training example every update to the input layer is a multiple of that example, so the
  sim tracks the 16 numbers x·W₁ instead of all 256 weights (exact algebra). Against the full 272-weight trainer the
  losses match to 1.6 × 10⁻⁹ over the first 8 steps at 200 random step-size pairs, and the verdicts match 200/200.
  For A and B the full trainer gives the same verdicts; B blows up at step 283 instead of 282. Rounding in the 16th
  digit moves it by one step, which is the same sensitivity this reel is about.
* Where to zoom was chosen by following the edge inwards, re-centring on the stretch with the most edge each time,
  until it wound into a spiral. Any spot on the edge stays rough; this one is the prettiest we found.
* The paper follows the edge over more than ten decades of zoom and in many settings (whole datasets, minibatches,
  ReLU, deeper networks). This reel covers about 4 decades of the simplest one.
* Box-counting the edge in each map gives a dimension that climbs from 1.03 in the full view (an almost smooth curve)
  to 1.9 in the deepest maps (a smooth curve is 1, a filled area is 2).

## Caption (paste as-is)

```
Every pixel here is an AI. I trained 69,984,000 of them.

Each one is the same tiny neural network (272 weights) with the same job: give the answer −1.39 for one input. It learns by gradient descent, the Calc III idea that trains today's AI. The gradient ∇L (272 partial derivatives) points uphill on the error, so each step goes the other way: w → w − η∇L. Repeat 500 times.

The only thing that changes from pixel to pixel is the step size η, one for each of its two layers. Blue: it learned. Red: it blew up.

Two of them, A and B, have step sizes 0.023% apart. A finds the answer by step 146. B swings wider and wider and blows up at step 282.

Zoom into the border between blue and red and it never smooths out. At ×12,000 it's still tangled, wound into spirals. The edge of learning is a fractal.

This was discovered in 2024 by Jascha Sohl-Dickstein ("The boundary of neural network trainability is fractal"). I rebuilt his single-example setup from scratch.

Did you expect AI training to be this sensitive? 👇

(Each map is 4,665,600 real training runs of 500 steps. 15 maps in all.)

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #calculus #machinelearning #fractal #ai
```

Exactly five hashtags.

## YouTube

Title:

```
Every Pixel Is an AI. The Edge of Learning Is a Fractal. #shorts
```

Description:

```
69,984,000 training runs of the same tiny neural network (272 weights, one training example), each with its own pair of step sizes, one per layer. Plain gradient descent, 500 steps: w → w − η∇L. Blue pixels learned; red pixels blew up. Two runs with step sizes 0.023% apart end up on opposite sides: one learns by step 146, the other blows up at step 282. Zooming 12,000× into the border between them, it never smooths out: it's a fractal.

Rebuilt from scratch following Jascha Sohl-Dickstein, "The boundary of neural network trainability is fractal" (2024), single-training-example condition.

#math #calculus #machinelearning #shorts
```

## Pinned comment

```
Why a fractal? Training is iteration: apply w → w − η∇L, then do it again, 500 times. The Mandelbrot set comes from iteration too (apply z → z² + c over and over and ask whether it runs off to infinity). Near the edge, a run teeters for hundreds of steps before it either settles or escapes, and a tiny change in η changes which way it tips. Those tipping points nest inside each other at every scale. B blew up at step 282; the same run with all 272 weights tracked separately (same maths, different rounding in the 16th digit) blew up at step 283.
```

## Audio

Keep the built-in track: ticks for the first gradient-descent steps, then a whir as they speed up; two tones that
follow A's and B's errors (A's settles, B's climbs); an impact when B blows up; a rising sweep as the map scans in; a
Shepard tone (a pitch that seems to rise forever) for the zoom, with a bell at ×10, ×100, ×1,000 and ×10,000.

## Replies to expect

* "Is this real?" → every map is 4,665,600 actual training runs; the code is in the repo (`edge/esim.py`).
* "Why does it matter?" → the step size (learning rate) is the most important knob in training, and the fastest
  settings sit close to the edge. This is why people add warm-up and learning-rate schedules: a tiny change can tip
  a run over.
* "Is this the Mandelbrot set?" → same idea (iterate and see whether it escapes), different function.
* "Why only one training example?" → it's the cheapest setting in the paper. The paper finds the same fractal edge
  with whole datasets, minibatches, ReLU and deeper networks.
