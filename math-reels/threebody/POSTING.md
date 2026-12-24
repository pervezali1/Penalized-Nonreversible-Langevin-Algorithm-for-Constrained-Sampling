# Posting kit — *Move one sun by 0.0001. A DIFFERENT sun gets thrown out.* (Burrau's three-body problem, 243,000 universes each run twice, dark theme, no narration, 30 s)

## Files

* Reel: `output/threebody_reel.mp4` — 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the end
  state replays the dance over the dimmed map, which is where the hook starts.
* Cover: `output/cover.png` — the hook over the dimmed map of 243,000 universes, the three suns mid-dance.
* Computation: `tbsim.py` (the story run, the nudged twin, step and method checks, the two map passes of 243,000
  runs each, about 50 minutes on 4 cores, and a rerun of 2,400 of those universes at finer steps, about 3 minutes;
  `python build.py <workdir>` runs everything).

## What's on screen (all of it is computed)

Burrau's problem: three point masses 3, 4 and 5 start at rest on the corners of a 3-4-5 right triangle, each sun
opposite the side of its own length (sun 3 at (1, 3), sun 4 at (−2, −1), sun 5 at (1, −1)). Newtonian gravity only,
G = 1, in a plane (a start at rest stays in its plane). Times are in the natural unit of these coordinates, not years.

* **The story run:** a logarithmic-Hamiltonian leapfrog (a time-rescaled method that takes small real steps in close
  passes), 6th order, step 0.01 in its rescaled time: 231,409 steps to t = 80, energy kept to 5 parts in a billion.
  The HUD clock shows the time floored to 0.1, and so does every time in the notes under it (an event at t = 56.359
  is shown as t = 56.3), so a note never runs ahead of the clock.
* **Close passes** (two suns closer than 0.1): 40 by t = 80, 20 of them before the ejection, 28 closer than 0.01.
  CLOSEST steps down at each new record: 0.0097 (t = 1.8), 0.0085 (t = 8.7) and the closest of all, suns 4 and 5
  0.000414 apart at t = 15.830 (shown as 0.0004 at t = 15.8).
* **The ejection:** sun 3 meets the escape test at t = 62.449 (more than 10 from the other two's centre, more than
  5 times their separation, moving away, with positive energy relative to them). Suns 4 and 5 leave as a pair with
  eccentricity e = 0.989 (a = 0.552, period 0.860).
* **The nudge:** sun 3 started at (1.0001, 3). Sun 4 is thrown out instead, at t = 56.359 (shown OUT AT t = 56.3;
  the original OUT AT t = 62.4). The twin's suns are drawn as rings; they ride on the original's suns until about
  t = 34 and part for good after t = 40 (the largest distance between matching suns first passes 0.001 at
  t = 8.760, 0.01 at 33.666, 0.1 at 40.555 and 0.5 at 44.682, on a 0.001 time grid).
* **Half the step:** both runs repeated at step 0.005 give the same suns (sun 3 at t = 62.449, sun 4 at t = 56.354).
  Steps 0.1, 0.05, 0.02, 0.01 and 0.005 all agree.
* **The map:** sun 3 started (at rest) on every point of a 540 × 450 grid, x from −7.5 to 6.5 and y from 4.83 down
  to −6.83, spacing 14/539 = 0.026 (BLOCK WIDTH 0.026; each block shows the universe at its centre); suns 4 and 5
  fixed. That's 243,000 universes, each run twice (step 0.1, then 0.05) until a sun is thrown out, up to t = 300:

| Class | Universes | Shown |
| --- | --- | --- |
| Both runs throw out sun 3, energy kept to 1 part in 10,000 in both | 108,792 | SUN 3 OUT 45% (cyan) |
| Both runs throw out sun 4, same check | 33,675 | SUN 4 OUT 14% (magenta) |
| Both runs throw out sun 5, same check | 7,245 | SUN 5 OUT 3% (amber) |
| Both runs throw a sun out, but disagree (31,650) or fail the energy check (11,846) | 43,496 | CAN'T CALL 18% (white) |
| At least one run still has all three dancing at t = 300 | 49,792 | 20% (navy) |

  CAN CALL 62% is 149,712 of 243,000 (61.6%). The percentages are whole-number roundings (half up) of exact
  fractions and add up to 100. The map lights each universe at the moment its first run throws a sun out, on a log
  clock from t = 1.5 to 300 shown under the HUD (THROWN OUT BY t = …, in tenths below 100 and whole numbers above),
  brighter for sooner; the four counters show the exact counts lit at each frame's clock value. Still-dancing
  universes stay navy. The legend reads: "Colour: same sun out in both runs. White: they disagree or lose accuracy.
  Navy: a run still dancing at t = 300 (20%)."
* **The zoom** (6 px per universe, then 18 px; nearest-neighbour blocks): among universes where both runs throw a sun
  out, the runs name the same sun in 73,714 of 75,909 quick ejections (first run before t = 30: 97%) and in 87,844
  of 117,299 slow ones (t = 30 or later: 75%).
* **Our start:** its block (centre (0.9935, 3.0118)) holds both (1, 3) and the nudged (1.0001, 3); the nudge is
  about 260 times smaller than the block (0.02597 / 0.0001 = 259.7). The HUD says so: BLOCK WIDTH 0.026, EACH BLOCK:
  THE UNIVERSE AT ITS CENTRE; OUR NUDGE 0.0001, 260 TIMES SMALLER. The highlighted block is navy because its centre
  universe is still dancing at t = 300 in the first run (see the honesty notes). Its 5 × 5 neighbourhood holds
  8 sun-3, 2 sun-4, 3 sun-5, 4 can't-call and 8 still-dancing universes.

## Honesty notes

* Exact: the counts are integers, recounted longhand in the build; the percentages are exact fractions rounded to
  whole numbers. Floating point: every orbit is double-precision arithmetic, and in chaos tiny rounding differences
  grow, which is why every universe is run twice. "Same answer twice" is evidence, not proof: no pixel is called
  correct, and individual universes in the static would come out differently with another integrator or step.
* How much of the white is the map's coarse steps: we reran a random 2,400 of the universes at steps 10 times finer
  (0.01 and 0.005), with the same escape test, energy check and classes. At the finer steps 74.3% of them can be
  called, 8.3% can't and 17.4% are still dancing, against 61.6%, 18.3% and 20.1% for the same 2,400 at the map's
  steps (the full map: 61.6%, 17.9% and 20.5%). 268 of their 438 can't-call universes become callable; of their 1,479
  coloured ones, 1,352 keep their colour, 18 switch to another colour, 48 turn white and 61 navy. So finer steps
  shrink the static a lot but don't remove it, and the map's percentages belong to its steps, its window and
  t = 300. The zoom says it on screen: "In between: chaos. The step size matters."
* Chosen: the window, t = 300, the escape test (checked every 32 steps), the energy check (1 part in 10,000), the
  two steps, the close-pass threshold 0.1 and the quick/slow split at t = 30. "Still dancing" means at least one of
  the two runs had no escape by t = 300 (in 31,339 of the 49,792 the other run did throw a sun out). One universe met
  the escape test at t = 300.002, on the step that crossed t = 300; it is counted as thrown out.
* The nudge's direction is chosen. Of the nudges we tried, from ±0.1 down to ±10^−12, every nudge of 10^−7 or less
  still throws out sun 3 between t = 61.5 and 63.5 at both steps (0.01 and 0.005). Between 10^−6 and 0.01, of either
  sign, every nudge changes the story: another sun is thrown out, sun 3 leaves at a clearly different time (t = 60.4
  for −0.001, t = 86.9 for −0.01), or the two steps disagree. +0.0001 throws out sun 4 at all five steps. −0.0001 is
  the white kind: it throws a sun out only after t = 120, and which one depends on the step and even on the last
  digits of the method's coefficients (sun 3 at t = 134.4 at step 0.01, sun 4 at t = 177.8 at step 0.005; with the
  middle coefficient recomputed from the others, a change of about 4 × 10^−15, sun 3 at t = 246.0 and still dancing
  at t = 300). The story run and the +0.0001 twin don't notice that change (sun 3 at t = 62.449, sun 4 at
  t = 56.359).
* The map block for our start is computed from the block's centre, not from (1, 3): it's navy (the first run still
  dancing at t = 300; the second throws out sun 4 at t = 221.5), while the exact start (1, 3) throws out sun 3 at
  t = 62.4. Universes 0.013 apart behaving differently is the point of the map.
* Second method: our run of the story with an adaptive 8th-order Runge-Kutta (DOP853, tolerance 10^−13) matches the
  13 close passes before t = 54.4 (times within 0.0009, distances within about 0.03%), the closest among them
  (0.000414 at t = 15.830), and throws out sun 3 near t = 62.5; from the nudged start it throws out sun 4 at
  t = 56.355. We use it only for those parts: after the ejection its pass count and the pair's exact orbit can shift
  with implementation details. A 4th-order version of our method at step 0.002 gives 40 passes, 28 below 0.01,
  20 before the ejection, the closest 0.000414, e = 0.9887 and sun 3 out at t = 62.447; from the nudged start, sun 4
  out at t = 56.353.
* e = 0.989 is the pair's osculating (two-body) eccentricity; it stays between 0.9886 and 0.9887 from the ejection
  to t = 80 because sun 3 still pulls a little. Lousto and Zlochower (2008) give the same value, e ≈ 0.989, for this
  pair.
* History: Meissel suggested the problem (1893) and Burrau worked out its early motion by hand (1913). Szebehely and
  Peters carried it to the end on a computer in 1967: the lightest body escapes and the other two leave as a binary,
  with the closest approach near t = 15.83 at about 0.0004 (as restated by Valtonen, Mikkola and Pietilä, 1995). Our
  run reproduces both. The ejection time depends on the escape test, so 62.4 is ours.
* "No usable formula": Bruns (1887) and Poincaré (1890) showed there are no further conserved quantities of the kind
  that would give a closed-form solution. Sundman (1912) found a series that converges for starts with nonzero angular
  momentum, far too slowly to use, and this start (at rest) has zero angular momentum.
* The show is named only in the caption: Netflix's own Tudum page gives Jan 14, 2027 for the 3 Body Problem season 2
  premiere (checked Dec 23, 2026). Nothing from the show is on screen.
* Simplified: point masses with no radii, no collisions, no relativity, a plane. "Suns" and "universes" are
  metaphors: each universe is one starting point of the same three masses.

## Caption (paste as-is)

```
Move one sun by 0.0001 and a DIFFERENT sun gets thrown out.

Three suns with masses 3, 4 and 5 sit at rest on the corners of a 3-4-5 triangle, each opposite the side of its own length. Let go: only gravity. It's Burrau's problem from 1913.

There's no usable formula for three bodies, so the computer takes every step. After 20 close passes (one just 0.0004 apart), the lightest sun, 3, is flung out and suns 4 and 5 leave as a tight pair.

Now start sun 3 just 0.0001 to the right. This time sun 4 is thrown out.

So I tried 243,000 starting spots for sun 3, each run twice with different step sizes. Colour means both runs agree who is thrown out (62%). White means they disagree or lose accuracy (18%). Navy means at least one run is still dancing at t = 300 (20%).

Near the pair you get clean rings: predictable. In between it's static, where neighbouring universes throw out different suns. Our 3-4-5 start sits in the static.

3 Body Problem season 2 is set to premiere on Netflix on Jan 14, 2027. The real problem still has no usable formula. Only computation.

Which sun would you bet on? 👇

(Newtonian point masses in 2D, G = 1, time in natural units. Each universe run twice, up to t = 300.)

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #physics #threebodyproblem #chaos #simulation
```

Exactly five hashtags.

When to post: the Netflix line is written for posting on or before Jan 13, 2027. Posting on Jan 14, change it to
"3 Body Problem season 2 premieres today on Netflix."; after that, to "3 Body Problem season 2 is now on Netflix."
Check the date again before posting, in case it moves.

## YouTube

Title:

```
Move One Sun by 0.0001 and a DIFFERENT Sun Gets Thrown Out #shorts
```

Description:

```
Burrau's three-body problem (1913), computed. Suns of mass 3, 4 and 5 start at rest on a 3-4-5 triangle. After 20 close passes (the closest 0.0004 apart), the lightest is thrown out and the other two leave as a tight pair (eccentricity 0.989). Start sun 3 just 0.0001 to the right and sun 4 is thrown out instead. Then 243,000 starting spots for sun 3, each run twice with different step sizes. Colour where both runs agree who is thrown out (62%), white where they disagree or lose accuracy (18%), navy where at least one run is still dancing at t = 300 (20%). Newtonian point masses in 2D, G = 1, natural units.

#math #physics #threebodyproblem #shorts
```

## Pinned comment

```
Why "no usable formula"? In the 1880s and 1890s Bruns and Poincaré showed that three bodies don't have enough conserved quantities to be solved in closed form, the way two bodies can. In 1912 Sundman did find a series solution, but it converges far too slowly to use, and it doesn't even cover this start: suns at rest have zero angular momentum. So the only way to know which sun leaves is to compute it, step by step. The map shows where even that gets hard: in the static, two runs that differ only in step size often disagree. Rerun 2,400 of the universes with steps 10 times finer and the white shrinks from 18% to 8% of them, but it doesn't go away.
```

## Audio

Keep the built-in track: each sun has a drone on a C-major chord (sun 5 low C, sun 4 E, sun 3 G) that swells with
its speed, so the close passes surge; every close pass adds a whoosh and the 0.0004 pass a sharp click. An ejection
is a falling tone with a sub hit. In the nudge the twin's drones are detuned by an amount that grows with its
distance from the original, a slow beating that turns into a clash after t = 40. The map reveal is a crackle of
grains (high for sun 3, middle for sun 4, low for sun 5, noise for can't call) whose rate follows the universes
resolving, and a rising Shepard tone runs under the zoom. The track is circular: it loops cleanly with the video.

## Replies to expect

* "Isn't this just rounding error?" → that's the point of running every universe twice, at two step sizes, with an
  energy check: colour only where both runs agree and stay accurate. Much of the white is the coarse steps: rerun a
  random 2,400 universes with steps 10 times finer and 268 of their 438 white ones become callable, while 1,352 of
  their 1,479 coloured ones keep their colour. But 8.3% stay white. The story run was checked at five step sizes and
  with a different method. Agreement is evidence, not proof.
* "Why start at rest?" → it's the classic setup from 1913 (Burrau's problem). Starting at rest also keeps the motion
  in a plane, so 2D is exact for this start.
* "What are the units?" → G = 1, distances in the units where the triangle's sides are 3, 4 and 5, and time in the
  matching natural unit. Not years.
* "What about collisions?" → point masses, so no collisions. The method shrinks its real time step in close passes,
  which is how a pass 0.0004 apart is followed accurately (the energy stays within 5 parts in a billion).
* "When is a sun 'out'?" → more than 10 from the other two's centre, more than 5 times their separation, moving away,
  with positive energy relative to them. It's a standard working test, not a proof that it never comes back.
* "Is this the show's problem?" → same physics question: three bodies, gravity only. The reel computes the classic
  3-4-5 version.
* "Didn't someone extend Sundman's series?" → Yes: around 1990 Qiudong Wang found a series for any number of bodies
  that also covers starts like this one, but it is also far too slow to use. In practice you still compute step by
  step.
* "Isn't there a statistical solution now (Stone and Leigh, 2019)?" → It gives the odds of each outcome over many
  starts, not which sun leaves from this one start, so you still have to compute it.
