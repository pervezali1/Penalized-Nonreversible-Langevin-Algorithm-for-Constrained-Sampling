# Posting kit — *Pick ANY number. It falls to 1. Nobody can prove it always will.* (Collatz: 10,000 numbers race down one glowing tree, dark theme, no narration, 30 s)

## Files

* Reel: `output/collatz_reel.mp4`: 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the end state
  is the whole tree with sparks raining into 1, and the rain keeps falling through the loop point.
* Cover: `output/cover.png`: the hook over the finished tree at 1.0 s, white trunk, sparks sliding into the glowing 1,
  HUD 10,000 | 849,666 | 10,000.
* Computation: `collatzsim.py` (every trajectory from 1 to 10,000 in exact integers, the tree, its traffic counted two
  ways, and a scan of every start below 10^9 for the record table; about a minute on 4 cores).
  `python collatzsim.py steps 97 871` answers comments with exact step counts (any size of number).
  `python build.py <workdir>` runs everything.

## What's on screen (all of it is computed)

The rule (the Collatz map): if n is even, halve it; if it is odd, take 3n + 1. Repeat until you reach 1.

* **6:** 6 → 3 → 10 → 5 → 16 → 8 → 4 → 2 → 1: 8 steps, highest value 16. The HUD counts the steps as the path draws.
* **27:** 111 steps; it climbs to 9,232 (at step 77) before falling to 1. A log-scale gauge beside the path shows every
  value of the trajectory in turn.
* **Every start from 1 to 10,000:** 849,666 steps in all, and all 10,000 reach 1. Joining every number to the number
  it steps to gives one tree (every number has exactly one successor): 21,664 distinct numbers and 21,663 segments,
  261 rings deep (the longest trip, 261 steps). While the tree grows ring by ring, the HUD shows how many of the
  tree's numbers lie within that many steps of 1 and the highest of them. The highest value anywhere in the tree is
  27,114,424, reached by 9,663 at step 48 of its 184 steps (the amber flight).
* **The release:** all 10,000 start on their own numbers and step toward 1 together, one step per frame. The HUD
  reads the exact stopping-time histogram at every frame:

| After step | 25 | 50 | 75 | 100 | 150 | 200 | 250 | 261 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arrived at 1 | 540 | 3,059 | 5,141 | 6,252 | 9,000 | 9,953 | 9,996 | 10,000 |

* **The trunk:** 9,996 of the 10,000 paths pass through 16 (all but 1, 2, 4 and 8, which start below it on the trunk);
  9,400 pass through 5 (94%) and 595 through 32.
* **The last 8:** after step 238 exactly 8 are still falling. 9,887 and 9,897 land at step 241, 6,591 at 243, 8,959 at
  246, 7,963 at 251, 6,943 at 256, 9,257 at 259, and 6,171 last, at step 261.
* **The ticker:** powers of 2 roll up to 2^71 = 2,361,183,241,434,822,606,848. Every value shown is exact; it rolls
  too fast at the start to show every exponent.
* **The July 2026 card** reads "July 2026: a ‘disproof’ passed the proof checker via a bug." (see the honesty notes).

## Honesty notes

* Every trajectory is iterated in exact integer arithmetic, and again by a second method (64-bit arithmetic with a
  table of earlier results); both agree on every step count and peak from 1 to 10,000. The traffic through each number is
  counted twice, by walking every path and by summing subtree sizes in reverse breadth-first order, and the two
  agree. The record table below 10^9 matches OEIS A006877 (record holder 670,617,279, with 986 steps), and every
  record holder was re-checked exactly; 2^71 is an exact integer.
* Floating point appears in the picture (the layout of the tree, the camera and the glow) and in one reply below: the
  drift of −0.139 bits per step is a double-precision sum of logarithms, checked against the log-gamma function. No
  displayed number is eased or interpolated: every counter shows an exact integer read from the computed data at
  that frame.
* Chosen, not computed: the shape. Each segment has unit length and turns +0.12 rad after an even number and −0.22 rad
  after an odd one; the tree is then rotated so it stands up, and the camera rolls it 20° and zooms in on the root
  for the trunk and the last 8. Those angles are a layout choice that makes the paths visible; the connections are
  exact, the shape is not a mathematical object. Width and brightness follow log(traffic).
* Chosen timing: the release runs at one step per frame up to step 226, then slows to 12 steps per second so the last
  8 can be followed; the HUD still shows the exact step and counts at every frame. The worked examples (6, 27) and the
  growth are drawn at eased speeds, and their counters show the step the drawing has reached. The rain in the loop
  launches 40 sparks a second from tips picked by a seeded generator (seed 75) and moves one step every 2 frames.
* "Checked by computer: every number below 2^71": D. Barina, "Improved verification limit for the convergence of the
  Collatz conjecture", The Journal of Supercomputing 81, article 810 (2025). The previous bound was 2^68.
* "Since 1937": the year usually given for when Lothar Collatz posed the problem (two years after his doctorate).
  Lagarias's history says he studied such problems in the 1930s; the problem first appeared in print decades later.
  "No accepted proof" because several preprints claim one; none has been accepted. The best partial result is Tao's
  (2019, Forum of Mathematics, Pi 2022): almost all starting values, in the sense of logarithmic density, fall below
  any function that tends to infinity. That is not a proof.
* The July 2026 card: on July 25, 2026 an AI-assisted Lean repository was published with a 'sorry'-free "proof"
  that the Collatz conjecture is false. Lean's kernel accepted it because of a soundness bug in its handling of nested
  inductive types (phantom parameters escaped type checking; using the bug took metaprogramming). An older release of
  the independent checker Nanoda also accepted it, because of a separate bug, so the two acceptances were not
  independent evidence. On July 28 the exploit was traced to the kernel bug and a minimal reproducer posted (Lean
  issue #14576); the fix (PR #14577) was in the nightly builds of July 29 and in release 4.32.2 (sources differ on
  that release's date). An oss-security advisory followed on August 2, and the bug later received CVE-2026-72844.
  The card says only that the "disproof" passed the proof checker via a bug: it names no one and makes no claim about
  anyone's intent. The conjecture is still open. Independent sources agree on these specifics (the oss-security post
  and its seclists mirror, GIGAZINE, the Lean issue and release notes, the kernel postmortem); the openwall.com and
  gigazine.net pages themselves could not be opened from the build machine, so their text was read through search
  results, and the story was re-checked by search on December 23, 2026.
* The yen prize for a solution is not mentioned: its current terms could not be confirmed.

## Caption (paste as-is)

```
Pick ANY number. It falls to 1. Nobody can prove it always will.

The rule: if it's even, halve it. If it's odd, triple it and add 1. Repeat. 6 goes 3, 10, 5, 16, 8, 4, 2, 1. 27 climbs all the way to 9,232 and still falls to 1, after 111 steps.

I ran every number up to 10,000: 849,666 steps, and every one of them reaches 1. Their paths form a single tree of 21,664 numbers, and 94% of them come in through 5. The last one home is 6,171, after 261 steps. The longest trip below a billion belongs to 670,617,279: 986 steps.

Computers have checked every number below 2^71 (Barina, 2025). In July 2026 a computer-checked "disproof" appeared, but it worked by exploiting a bug in the proof checker itself, and the bug was fixed within days. There is still no accepted proof. Paul Erdős reportedly said mathematics may not be ready for such problems (as quoted by Lagarias).

Comment your number and I'll reply with how many steps it takes.

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #collatzconjecture #numbertheory #unsolvedproblems #mathematics
```

Exactly five hashtags.

## YouTube

Title:

```
Pick ANY Number. It Falls to 1. Nobody Can Prove It Always Will #shorts
```

Description:

```
The Collatz problem, computed. Even: halve it. Odd: triple it and add 1. Every start from 1 to 10,000 reaches 1: 849,666 steps in all, along one tree of 21,664 numbers. 27 climbs to 9,232 and falls in 111 steps; 9,663 climbs to 27,114,424; 94% of all paths come in through 5; the last one home is 6,171, after 261 steps. Every number below 2^71 has been checked by computer (Barina, 2025). In July 2026 a computer-checked "disproof" turned out to exploit a bug in the proof checker, since fixed. There is still no accepted proof, more than 80 years after Collatz posed it.

#math #collatzconjecture #numbertheory #shorts
```

## Pinned comment

```
Comment a number and I'll reply with its steps, computed exactly. A few to start: 97 takes 118 steps and peaks at 9,232. 871 takes 178 and peaks at 190,996. 1,000,000 takes only 152. The record below a billion, 670,617,279, takes 986 steps and peaks at 966,616,035,460. (The tree's bends are a layout choice: even numbers turn one way, odd numbers the other. Which number joins which is exact.)
```

## Audio

Keep the built-in track. Pitch follows the value on a log scale (doubling the value raises it 3 semitones), so 6's
path and 27's climb play as melodies and every path ends on the same falling figure, 4, 2, 1; 27's peak, 9,232, is
the top note, held. The tree grows to a rising harp glissando, one string per 10 rings; the 9,663 flight is a noise
sweep that follows its value. In the release, arrivals at 1 plink: one per arrival up to 3 per step, louder where
more arrive (a shower around steps 40 to 100, thinning to single drops). The last 8 ping with their pulsing rings
over a tension tone that climbs a semitone each time one of them lands, and 6,171 lands as a bell, answered by the
pitch of 1. The 2^71 ticker ticks each time the exponent changes, the July card glitches with a bit-crushed stutter,
and each spark of the rain plinks as it reaches 1, across the loop. Under it all, a low drone opens its filter as the
tree fills.

## Replies to expect

* "I tried 97" → 118 steps, peaking at 9,232 at step 84: it falls into 27's path. (Answer any number with
  `python collatzsim.py steps <n>`; it is exact for numbers of any size.)
* "1,000?" → 111 steps and a peak of 9,232, exactly like 27: 1,000 → 500 → 250 → 125 → 376 → 188 → 94, and 27 also
  reaches 94 at step 6.
* "Why not just check every number?" → there are infinitely many. Computers have checked everything below 2^71, about
  2.4 × 10^21. A counterexample would need a loop that never reaches 1 or a path that grows forever, and no check can
  rule those out for all numbers.
* "Didn't someone prove it?" → no accepted proof. Several preprints claim one, and machine-checked partial results
  have been claimed too, but none settles it. The strongest accepted partial result is Tao's (2019): almost all numbers
  fall to almost bounded values, which is not the same as all.
* "What happened in July 2026?" → someone published a Lean "proof" that Collatz is false, which the proof checker
  accepted because of a bug in the checker itself. The bug was reported and fixed within days (Lean 4.32.2). It
  showed a flaw in the checker, not a counterexample.
* "Why does the tree bend like that?" → a drawing choice: each step turns slightly one way after an even number and
  the other way after an odd one. The bends make the 10,000 paths visible; which number joins which is exact.
* "Why do they all fall?" → on average a step shrinks a number: about a third of the steps are 3n + 1 and the rest
  halve, which loses about 0.138 bits per step. Measured over these 849,666 steps: −0.139 bits per step. A tendency is
  not a proof.
