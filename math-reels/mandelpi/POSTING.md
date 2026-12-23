# Posting kit — *π is hiding in the Mandelbrot set (3,141,592,655 steps)* (escape counts to gap 10⁻⁹, dark theme, no narration, 30 s)

## Files

* Reel: `output/mandelpi_reel.mp4` — 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: it opens on its
  own end state (the whole set, with the 3,141,592,655-step orbit glowing in the lens) and returns to it.
* Cover: `output/cover.png` — the hook over the whole set, with the lens on the gap-10⁻⁹ orbit's glowing cross.
* Computation: `mandelsim.py` (every escape count in double-double arithmetic, the orbits, the lens histograms, the
  tan samples and the pictures of the set: a few minutes; the independent 240-bit re-runs of the two deepest counts
  take about half an hour on two cores). `scene.py` draws, `audio.py` makes the sound, and `python build.py <workdir>`
  runs everything.

## What's on screen (all of it is computed)

The rule, and the counting convention used everywhere: start at z₀ = 0, repeat z → z² + c, and let N be the first n
with |z_n| > 2. (Other conventions shift N by 1.) Points of the Mandelbrot set never escape; the colours of the
picture are the escape counts of the points around it.

* **The rule:** c = −0.75 + 1i (gap 1 above the neck) escapes after 3 steps; its three hops are drawn over the
  picture at the same scale (the z-plane laid on the c-plane), the last one outside the dashed circle |z| = 2.
* **The neck,** c = −3/4 + i·gap, where the big bulb meets the heart:

| Gap | 1 | 0.1 | 0.01 | 10⁻³ | 10⁻⁴ | 10⁻⁵ | 10⁻⁶ | 10⁻⁷ | 10⁻⁸ | 10⁻⁹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Steps | 3 | 33 | 315 | 3,143 | 31,417 | 314,160 | 3,141,593 | 31,415,927 | 314,159,266 | 3,141,592,655 |
| Steps × gap | 3 | 3.3 | 3.15 | 3.143 | 3.1417 | 3.14160 | 3.141593 | 3.1415927 | 3.14159266 | 3.141592655 |

  Gold digits are the leading digits that match π = 3.14159265358… At gap 10⁻⁹, steps × gap = 3.141592655: π to
  8 decimals. For gaps 0.1 and 0.01 the counter ticks up hop by hop as the lens draws each point (exact at every
  frame); the counts for 10⁻³ to 10⁻⁸ roll in once each; for 10⁻⁹ the counter starts from 0 and shows the number of
  steps behind each snapshot as the lens builds the orbit up, landing on 3,141,592,655.
* **The dent,** c = 1/4 + gap, on the other side of the heart, where it's steps × √gap:

| Gap | 0.01 | 10⁻⁶ | 10⁻¹⁰ | 10⁻¹⁴ | 10⁻¹⁸ |
| --- | --- | --- | --- | --- | --- |
| Steps | 30 | 3,140 | 314,157 | 31,415,925 | 3,141,592,652 |
| Steps × √gap | 3.0 | 3.140 | 3.14157 | 3.1415925 | 3.141592652 |

* **The strip:** where the dent orbit lands on the real line (log of its visits per 0.001-wide bin, one scale for all
  gaps, so the spike at ½ grows decade by decade; for gap 0.01 its points are drawn one by one as dots). At gap 10⁻¹⁸, all but 1,999
  of its 3,141,592,652 steps land within 0.001 of ½. (Checked two ways: the sim counts them in its loop, and the two
  bins either side of ½ hold exactly that many.)
* **Why (the tan picture):** near the dent write z = ½ + w; one step is w → w + w² + gap. Measure w in units of √gap
  and time in steps × √gap, and the steps follow du/ds ≈ 1 + u², whose solution is u = tan(s − s₀). The orbit comes
  in from far left and escapes far right: it rides one whole branch of tan, and one branch is exactly π wide. The
  panel plots the real dent orbits for gaps 10⁻², 10⁻⁴, 10⁻⁶ and 10⁻⁸ rescaled this way; their spans in rescaled
  time (steps × √gap) are 3.0, 3.12, 3.14 and 3.1414, and they close in on the amber tan curve.
* **The lens** is a z-plane window centred on z = −½ (the point the neck orbits crawl past), laid over the c-plane
  picture. For gaps 0.1 and 0.01 it draws every point of the orbit, hop by hop: they ping-pong across −½. For
  10⁻³ to 10⁻⁹ it shows the log-density of all the orbit's points (a 1024² histogram of the window, half-width 0.14,
  filled inside the double-double loop), which tightens into a cross. For 10⁻⁹ it builds up from 18 snapshots of
  that histogram: the orbit creeps in along the real axis first, and only in its final stretch shoots out along the
  imaginary axis.
* **History:** Dave Boll spotted the pattern in 1991 (posted to the sci.math newsgroup). The dent was proved in 2001
  (Klebanoff, *Fractals* 9(4), 393–402). A proof for the neck (and for c = −5/4) was posted in May 2025 by
  Brockmoeller, Scherz and Srkalovic (arXiv 2505.07138); it is a preprint.
* **The honesty chip:** at gap 10⁻⁸, the same loop in ordinary 64-bit floating point gives 7,853,981,629 steps
  instead of 314,159,266.

## Honesty notes

* **Exact:** every escape count. They are computed in double-double arithmetic (two 64-bit floats per number, about
  106 bits; Dekker's error-free sums and products, no fused multiply-add), and every one of them is re-run
  independently in 240-bit integer fixed point (Python integers). All agree, and no escape is borderline: in the
  240-bit runs, the step before each escape is clearly inside |z| = 2 and the escaping step clearly outside. The neck counts
  also match the OEIS entry A097486 as far as it goes (gap 10⁻⁸). The 240-bit run rounds too (every product is
  floored to 2⁻²⁴⁰), so the reel says "checked at 240 bits", not "exact".
* **Floating point:** the pictures of the set are 64-bit escape-time renders (smooth count and distance estimate),
  coloured for looks. The lens histograms, the strip and the tan samples come from the double-double orbits.
* **Chosen:** the lens window (centre −½, half-width 0.14) and its tonemapping (log of the visit counts, softened,
  on one fixed scale so the cross brightens decade by decade); the strip's 0.001 bins and the "within 0.001 of ½"
  threshold; which gaps are shown (every decade at the neck, every fourth decade at the dent); the colours.
* **Simplified:** the tan picture is labelled "why", not "proof": the continuum equation du/ds = 1 + u² is the
  standard heuristic, not the 2001 proof. Its x-axis, "steps × √gap", is shifted so that 0 is where the orbit passes ½.
  The neck has its own version of the argument (two steps at a time), which the reel doesn't show. The orbit lens is
  a z-plane overlay on the c-plane picture, not part of it. In the c-plane picture the gaps 0.1 and 0.01 are drawn to
  scale; smaller gaps are too small to see there, so from 10⁻³ on only the lens and the counter follow them.
* **Floats:** two separate 64-bit implementations agree on 7,853,981,629, and their first steps match Python's own
  floats bit for bit, so it's the arithmetic, not a bug: for hundreds of millions of steps the orbit hovers near −½
  while tiny changes add up, and a 64-bit float's rounding at every step adds up too, enough to steer it wrong. At the
  dent, 64-bit floats already drift at gap 10⁻¹²: 3,141,625 steps instead of 3,141,591.

## Caption (paste as-is)

```
π is hiding in the Mandelbrot set. Count the steps: 3,141,592,655.

The rule: pick a point c, start at 0, square it and add c, again and again. Count the steps until it gets farther than 2 from 0.

Aim just above the "neck" of the set, a tiny gap above c = -0.75. Gap 0.1: 33 steps. Gap 0.01: 315. Gap 0.001: 3,143. Shrink the gap 10× each time and the steps spell out π. At gap 10⁻⁹ it takes 3,141,592,655 steps: steps × gap = 3.141592655, π to 8 decimals.

The dent on the other side (c = 0.25 + gap) does it too, with steps × √gap: 3,141,592,652 steps at gap 10⁻¹⁸.

Why? Near the dent, the rescaled orbits trace a tan curve, and one branch of tan is exactly π wide.

Dave Boll spotted this in 1991. The dent was proved in 2001. A proof for the neck was posted in 2025 and is still a preprint.

Ordinary 64-bit floats get it badly wrong: 7,853,981,629 steps at gap 10⁻⁸ instead of 314,159,266. Every count here uses 106-bit arithmetic, re-checked at 240 bits.

Would you have guessed π hides in a fractal? 👇

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #pi #mandelbrot #fractals #mathematics
```

Exactly five hashtags.

## YouTube

Title:

```
π Is Hiding in the Mandelbrot Set (3,141,592,655 Steps) #shorts
```

Description:

```
π in the Mandelbrot set, computed. Start at z = 0, repeat z → z² + c, and count the steps until |z| > 2. Just above the neck (c = -3/4 + gap·i): gap 0.1 takes 33 steps, gap 0.01 takes 315, and gap 10⁻⁹ takes 3,141,592,655, so steps × gap → π (8 decimals at 10⁻⁹). At the dent (c = 1/4 + gap) it's steps × √gap: 3,141,592,652 steps at gap 10⁻¹⁸. Why: near the dent the rescaled orbits follow a tan curve, and one branch of tan is π wide. Spotted by Dave Boll in 1991; the dent was proved in 2001 (Klebanoff), and a proof for the neck was posted in 2025 (a preprint, arXiv 2505.07138). Every count is computed in double-double (106-bit) arithmetic and re-checked in 240-bit fixed point; ordinary 64-bit floats get 7,853,981,629 at gap 10⁻⁸ instead of 314,159,266.

#math #pi #mandelbrot #shorts
```

## Pinned comment

```
Why tan? Near the dent, write z = ½ + w. One step does w → w + w² + gap. Measure w in units of √gap and time in steps × √gap, and the steps become du/ds = 1 + u², solved by u = tan(s). The orbit comes in from far left and escapes far right: it rides one whole branch of tan, which is π wide. So steps × √gap → π. That's the heuristic, not the proof (the dent was proved in 2001). The neck has its own version, looking at two steps at a time; its proof was posted in 2025 and is still a preprint. Counting convention: z₀ = 0, N = the first n with |z_n| > 2.
```

## Audio

Keep the built-in track: a tick for every hop of the drawn orbits, panned left or right by the side of −½ the orbit
lands on (its real ping-pong), so gap 0.1 is a stereo patter and gap 0.01 a whirr; each deeper decade is a whirr that
rises with the log of the step count, and the 10⁻⁹ counter ticks once per snapshot, higher as the count grows. Every
new digit of π that the count matches rings a bell on a pentatonic scale
(3-1-4-1-5-9-2-6-5), and the dent plays the same melody an octave lower. A rising sweep under the zooms, a hum that
breathes with the glowing cross, a pad under the tan picture, a low drone under the history, a detuned buzz on the
wrong float count and a chime on the right one.

## Replies to expect

* "Is it exactly π?" → No single count is: each one is a whole number, and steps × gap creeps closer to π as the gap
  shrinks, about one digit per decade. At gap 10⁻⁹: 3.141592655 against π = 3.14159265358…
* "My program gets a different number." → Check the convention: here z₀ = 0 and N is the first n with |z_n| > 2;
  starting from z₁ = c shifts N by 1. And ordinary doubles break down: at the neck by gap 10⁻⁸, at the dent by
  gap 10⁻¹². Use double-double or more.
* "Why do floats fail?" → For hundreds of millions of steps the orbit hovers near −½ while tiny changes add up. A
  64-bit float rounds at every step, and those rounding errors add up too, enough to change the answer. Double-double
  keeps about twice as many digits.
* "Is the neck proof accepted?" → It was posted on arXiv in May 2025 and, as far as we found, hasn't appeared in a
  journal yet. The dent was proved in 2001, in the journal *Fractals*.
* "Does it work anywhere else?" → The 2025 preprint also covers c = −5/4, where the next bulb along pinches off, and
  its title is "Pi in the Mandelbrot set everywhere".
