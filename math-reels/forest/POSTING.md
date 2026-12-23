# Posting kit: *One extra tree burns the forest* (percolation: 1,000 forests and the 59.3% cliff, dark theme, no narration, 30 s)

## Files

* Reel: `output/forest_reel.mp4`: 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the finished
  fire's embers, the pulse along the burn path and the lens on the added tree carry straight through the loop point.
* Cover: `output/cover.png`: the hook over the burned-through forest, with the cyan burn path and the lens on tree
  number 174,309.
* Computation: `forestsim.py` (breadth-first fires, union-find tipping counts and the 1,000-forest mosaic, about
  100 s on 3 threads; `python build.py <workdir>` runs everything).

## What's on screen (all of it is computed)

The model is site percolation: a 540 × 540 grid (291,600 squares). A random shuffle of all the squares is the
planting order, and a forest with n trees is the first n squares of that order. Fire starts in every tree of the top
row and spreads one step at a time to the trees directly above, below, left or right (no diagonals, no wind, no
terrain). A forest *burns through* when the fire reaches the bottom row.

* **The rules (a toy forest):** 24 × 24 = 576 squares, 280 trees. Lit along the top, 44 trees burn and the fire is
  out at step 14 without reaching the bottom.
* **Fire 1:** the hero forest (planting order seed 75) with 174,308 trees. 16,408 burn (9.4% of the trees), the last
  at step 373, and the fire gets no further than row 150 of 540.
* **The one tree:** tree number 174,309 in the planting order, at row 90 and column 176 counting from 1 at the top
  left. The square above it belongs to a 6,464-tree cluster that burned in fire 1. The squares below and to the right
  of it belong to one cluster of 76,127 trees that touches the bottom edge but not the top (and the square to its left
  to a 5-tree pocket).
* **Fire 2:** the same forest plus that tree, lit the same way. Up to step 161 it is identical to fire 1; the new tree
  catches at step 162 (the square above it burned at step 161), the fire reaches the bottom at step 1,134 and the last
  tree burns at step 1,311. 92,541 trees burn (53.1% of the trees), 5.6 times as many as fire 1, and exactly
  16,408 + 1 + 76,127 + 5.
* **The cyan path:** a shortest chain of touching trees from the top row to the bottom row: 1,135 trees, one per step
  from step 0 to step 1,134, through the added tree.
* **The mosaic:** 1,000 forests (seeds 1 to 1,000, each with its own random planting order; ours is seed 75, tile 75).
  For each one the exact tipping count n*: the number of trees at which a top-to-bottom chain first appears. The dial
  sweeps the share of squares with trees, the counter shows the exact number of forests whose n* has been reached, and
  each tile flips to its burned-through picture when the dial passes its n*. The dial moves in steps of 0.01%: a
  reading of p% means exactly round(p% × 291,600) trees, the same rule as the table below, so every paused frame
  agrees with it. The one exception is the last reading, our own tipping count: 174,309 trees, shown as 59.78% with
  "TREE #174,309" under it (59.78% rounded to whole trees would be 174,318, by which point one more forest has tipped).

| Share of squares with trees | 57% | 58% | 59% | 59.3% | 60% | 61% |
| --- | --- | --- | --- | --- | --- | --- |
| Forests burned through (of 1,000) | 0 | 6 | 269 | 520 | 938 | 1,000 |

* **The cliff:** the first forest tips at 57.37% (seed 4), the last at 60.65% (seed 799), so under 57.3% none has
  burned through and over 60.7% all have. The median tipping density is 59.28%: 436 forests have tipped at 59.2% and
  520 at 59.3%, so half have tipped by 59.3%. Ours tips at 59.78% (174,309 of 291,600 squares), the 865th of the 1,000
  (864 tip earlier, none at the same count). The dial ends exactly on our count, where the counter reads 865.
* **The tiles** are exact area averages of each 540 × 540 forest down to 22 × 22 pixels (burned area magenta, unburned
  trees dark cyan), stored at 81 dial levels (57.00% to 61.00% in steps of 0.05%) plus each forest's own n*; a tile
  always shows the last stored level at or below the dial, so it flips on exactly the right frame.

## Honesty notes

* **Exact:** every tree count, burned count, step number and tipping count is an exact integer from the simulation.
  Fires are breadth-first searches; tipping counts come from union-find with virtual top and bottom nodes. The hero's
  tipping count was confirmed three ways (union-find, a binary search with the fire, and an incremental fire that
  plants the trees one at a time), and the incremental fire also reproduces both burned counts, 16,408 and 92,541. For
  every one of the 1,000 forests the fire was rerun at n* − 1 (does not burn through) and at n* (does). The rolling
  counters show the exact count on every frame: they are precomputed from the frame schedule, never interpolated.
* **Floating point:** the percentages (exact ratios rounded to one or two decimals), the tile pictures (area
  averages), the medians and means.
* **Chosen:** seed 75 for the hero forest was inherited from the concept and kept fixed. It was not picked for drama:
  it tips late, 865th of the 1,000. The mosaic uses seeds 1 to 1,000 and the average uses seeds 1 to 4,000. Also chosen:
  the grid size 540, the dial range 57% to 61%, the lens window (11 × 11 squares), the colours and the pacing. The fires
  play at a varying speed (the step counter always shows the true step). The cyan path is one shortest path of
  possibly many: the first that the breadth-first search finds, with neighbours taken in the order up, down, left,
  right.
* **Simplified:** this is a model, site percolation on a square grid with 4 neighbours: no wind, no terrain, no fuel
  differences, and a tree burns for exactly one step. "Every forest has a tipping tree" holds for a fixed planting
  order, because adding trees can only join chains, never cut them: once a forest burns through, every bigger forest
  in the same order does too.
* **The threshold:** for an endless grid the tipping density is 0.59274605079210(2) (Jacobsen 2015), known only from
  large computations; no formula is known. Finite forests scatter around it (standard deviation 0.46 percentage
  points across our 4,000). The 4,000-forest mean is 59.258%, 0.017 percentage points (2.3 standard errors) below the
  endless-grid value, consistent with a finite-size shift plus noise. The reel does not measure the threshold; the
  screen says "about 59.3%", which is what the 1,000-forest median (59.28%) and the literature value both round to.
* **Analogies:** wildfires and epidemics are mentioned in the caption as analogies only. Real fires have their own
  thresholds, and 59.27% belongs to this grid model.
* In the code, rows and columns count from 0: the added tree is at row 89, column 175 there.

## Caption (paste as-is)

```
This fire stopped dead. I added ONE tree, and the same fire burned right through.

The forest: a 540 × 540 grid, each square a tree or empty at random. Fire starts along the top edge and jumps only to touching trees (up, down, left, right). With 174,308 trees, 16,408 burn and the fire dies 150 rows down. Add tree number 174,309 and 92,541 burn, 5.6 times as many: that one tree joined the burning patch to a cluster of 76,127 trees that reaches the bottom edge.

It isn't luck. Plant the trees one at a time in a random order, and every forest has its own tipping tree. I planted 1,000 random forests: at 58% trees, 6 burn through. At 60%, 938 do. Half have tipped by about 59.3%. Ours tipped at 59.78%, the 865th of the 1,000.

For an endless grid the tipping point is 59.2746…% (Jacobsen, 2015). It's known only from huge computations: nobody has a formula for it.

It's a simple model (no wind, no terrain, fire only spreads to touching trees), but the same kind of tipping point is used as a picture of how wildfires and epidemics spread.

Would you have guessed one tree could make a fire 5.6 times bigger? 👇

(Every fire simulated square by square. Our 1,000 forests tip at 59.28% on the median; 4,000 forests average 59.26%.)

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #percolation #probability #physics #simulation
```

Exactly five hashtags.

## YouTube

Title:

```
This Fire Stopped. ONE More Tree and It Burns Right Through #shorts
```

Description:

```
Site percolation, computed. A 540 × 540 forest, each square a tree or empty at random. Fire starts along the top edge and spreads only to touching trees (a model: no wind, no terrain). With 174,308 trees the fire burns 16,408 and dies. Add one tree, number 174,309 in the planting order, and 92,541 burn (53.1% of the trees), reaching the bottom at step 1,134. Across 1,000 random forests: at 58% trees 6 burn through, at 60% 938 do, and half have tipped by about 59.3%. For an endless grid the threshold is 59.2746…% (Jacobsen 2015), known only numerically.

#math #percolation #probability #shorts
```

## Pinned comment

```
Why is there no formula? If you open the links between neighbouring squares at random instead of the squares themselves (bond percolation), the threshold on this grid is exactly 1/2: Harry Kesten proved it in 1980. For squares (site percolation, this reel) no exact value is known. The best estimate is 0.59274605079210(2), from Jesper Jacobsen's 2015 computations; the (2) is the uncertainty in the last digit. Finite forests scatter around it: our 1,000 tipped anywhere from 57.37% to 60.65%, and 4,000 forests average 59.26%.
```

## Audio

Keep the built-in track: a crackle whose grains follow the number of trees catching fire in each frame (one grain
per tree in the toy forest), over a low drone whose filter opens as the burned share rises. Dead air when fire 1 dies;
the rewind is fire 1's own crackle played backwards and fast. A bright pluck when the added tree appears, a soft tick
when it catches at step 162, and a boom when the fire reaches the bottom at step 1,134. In the mosaic every forest
that burns through is a plink, pitched by its tipping density (earlier is lower) and panned by its column, so the
flips arrive as a burst of rain on the cliff. A bell when the dial lands on 59.3%, a chime when it lands on our
forest's tipping count, and a chord over the end state.

## Replies to expect

* "Real fires don't work like that" → right, it's a model on purpose: the simplest one, with no wind, slope or fuel.
  Real fires have their own tipping points. The point is that a sharp tipping point exists at all.
* "So 59.3% is the danger line for real forests?" → no. The number belongs to this grid model (square grid, 4
  neighbours). Change the grid or the neighbours and it changes. What carries over is the cliff, not the value.
* "Did you pick the tree?" → no. The planting order is a random shuffle (seed 75, fixed in advance), and the tipping
  tree is whichever one completes the first top-to-bottom chain. Ours tipped later than most: 865th of the 1,000.
* "Why does the fire stop when 60% of the squares are trees?" → trees only connect side by side. Below the tipping
  point they form separate patches, and the burning patch is ringed by gaps. Individual forests tip anywhere from
  57.37% to 60.65%; this one tipped at 59.78%.
* "Why 59.3% on screen but 59.2746…% in the caption?" → the screen rounds to one decimal. Our 1,000 forests' median
  (59.28%) and the endless-grid value (59.2746…%) both round to 59.3%.
