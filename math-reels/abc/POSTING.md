# Posting kit — *Two AI teams say they proved this: a + b = c* (the abc conjecture, every sum below 100 million, dark theme, no narration, 30 s)

## Files

* Reel: `output/abc_reel.mp4` — 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the beam stays
  parked, a glint keeps running up it and the record star keeps pulsing through the loop point. The AAC track decodes
  to exactly the 30 s loop (no padding after it), so the sound wraps cleanly too.
* Cover: `output/cover.png` — the hook over the full sky: every star dark under a beam raised to tilt 1.627, except
  one magenta star above it, 2 + 3¹⁰·109 = 23⁵.
* Computation: `abcsim.py` (a radical sieve to 10^8, an exhaustive search for every hit, two independent completeness
  checks, every ordinary sum within a factor of 100, and a totient sieve; about 6 minutes, most of it the ordinary
  sums; `python build.py <workdir>` runs everything).

## What's on screen (all of it is computed)

Take a + b = c with a < b and no shared factor. The reel's "prime product" is the radical rad(abc), the product of the
distinct primes dividing a, b and c. A "hit" (an abc triple) has rad(abc) < c. A sum's "tilt" is its quality,
q = ln c / ln rad(abc). The abc conjecture (Masser and Oesterlé, 1985): for every ε > 0 only finitely many hits have
q > 1 + ε.

* **4 + 9 = 13:** 4 = 2·2, 9 = 3·3 and 13 is prime, so the prime product is 2 × 3 × 13 = 78 > 13: not a hit.
* **1 + 8 = 9:** 8 = 2·2·2 and 9 = 3·3, so the prime product is 2 × 3 = 6 < 9: a hit, tilt ln 9 / ln 6 = 1.2263.
* **Below 100:** 1,501 such sums, exactly 6 hits: 1 + 8 = 9, 5 + 27 = 32, 1 + 48 = 49, 1 + 63 = 64, 1 + 80 = 81 and
  32 + 49 = 81. The best tilt among them is 1.2920 (1 + 80 = 81).
* **Every sum below 100,000,000:** 1,519,817,738,182,953 sums and 8,987 hits. Hits below 10, 100, 1,000, …, 10^8:
  1, 6, 31, 120, 418, 1,268, 3,499, 8,987 (the published table).
* **Best tilt so far,** in order of c (the HUD steps through these as the count runs):

| Sum | 1 + 8 = 9 | 1 + 80 = 81 | 3 + 125 = 128 | 1 + 2,400 = 2,401 | 1 + 4,374 = 4,375 | 2 + 6,436,341 = 6,436,343 |
| --- | --- | --- | --- | --- | --- | --- |
| Tilt | 1.2263 | 1.2920 | 1.4266 | 1.4557 | 1.5679 | 1.6299 |

* **The record** (Eric Reyssat, 1987): 2 + 3¹⁰·109 = 23⁵, that is 2 + 6,436,341 = 6,436,343. Its prime product is
  2 × 3 × 109 × 23 = 15,042; c is 427.89 (shown as 428) times bigger; tilt 1.629912 (HUD 1.6299, card 1.63, and
  15,042^1.63 = 6,441,813, 0.085% above 6,436,343). Only one other sum below 10^8 reaches tilt 1.6, the runner-up
  121 + 48,234,375 = 48,234,496 (11² + 3²·5⁶·7³ = 2²¹·23, prime product 53,130, tilt 1.625991, shown as 1.6260; found
  by Benne de Weger).
* **Tilt, not height:** the record card defines tilt on screen ("tilt = the power that turns the prime product into
  c", with 15,042^1.63 ≈ 6,436,343). The runner-up sits higher on the chart (c beats its prime product about 908
  times, against 428) but on a lower ray from the corner, so the headline says the record "has the steepest tilt".
* **The beam:** ABOVE THE BEAM counts the hits whose tilt exceeds the beam's: 8,987 at 1.0, 1,801 at 1.1, 384 at 1.2,
  98 at 1.3, 25 at 1.4, 4 at 1.5, 2 at 1.6, and 1 for any tilt from 1.6260 to 1.6299. It parks at 1.627.
* **The chart:** across is log10 of the prime product, up is log10(c ÷ prime product) ("c beats it by"), so the beam
  at tilt t is exactly the ray y = (t − 1)·x from the corner. Window: x 0 to 8.6, y −2 to 3.4. The stars are all
  8,987 hits. The dust is every ordinary sum whose prime product is less than 100 times c ("down to ÷100", the
  window's bottom edge): 1,039,343 sums, 445,897 of them inside the window (the rest have prime products above
  10^8.6 and lie past the right edge).

## Honesty notes

* Exact: radicals are exact integers from a sieve to 10^8 (checked by trial division on 22,004 numbers: every n below
  2,000, 20,000 drawn at random, 10^8 − 1 and the large terms of the two best sums). Every hit was re-verified with
  trial-division radicals and exact gcds. The hit list is complete for c < 10^8 by an exact
  bound, not by testing each sum: if x is whichever of a, b has the smaller prime product, a hit needs
  rad(x)² · rad(c) < c, so the search scans only those x (and skips every c with 2·rad(c) ≥ c). A brute force over
  every pair for c < 10^6 and a less-pruned search for c < 10^7 return identical lists, and the decade counts match
  the published table. The same search with "100 times c" in place of c produces the dust; a direct enumeration of
  all 60,795,197 sums with c ≤ 20,000 agrees with it (23,956 of them are within a factor of 100).
* SUMS COVERED is the number of coprime sums a < b with c < 10^8, Σ φ(c)/2 over 3 ≤ c ≤ 99,999,999, from a totient
  sieve with exact 64-bit sums, cross-checked by the Dirichlet hyperbola recursion for Φ(10^8). These sums are covered
  through the bound above, not tested one by one. The count for c ≤ 10^8 would be 20,000,000 larger; the reel uses
  c < 10^8 throughout. The rolling HUD shows the exact count at each frame's c (every digit below a billion, then
  rounded to 3 significant figures: 1.52 QUADRILLION); nothing is interpolated.
* Floating point: tilts, chart positions (logarithms), the beam's tilt readout and the 15,042^1.63 check are double
  precision; every displayed digit was asserted.
* Chosen: the camera windows (the corner for the two examples, a wider view for the rain of the sums below 100, the
  full window, a close-up of the record), the count's schedule (c = 100 at 12.4 s, 10^4 at 13.4 s, 10^6 at 14.6 s,
  6,436,343 at 15.3 s, 10^8 at 17.6 s), the beam's path and its parking tilt 1.627 (any tilt between the two best
  leaves exactly one star above), the dust's cut at 100 times c, and seed 75 for the radical spot checks, the sound
  and the twinkle. The glint that runs up the parked beam every 2.5 s and the gentle twinkle of the covered stars are
  decoration: they change no number on screen.
* "The best ever found" is the literature's record, not something this search proves: it covers only c < 10^8.
  ABC@Home enumerated every hit with c < 10^18 (about 14.5 million) and Reyssat's 1987 triple is still the highest
  tilt known.
* Simplified: "prime product" for radical, "tilt" for quality, "hit" for abc triple. "Tilt it even a hair, and only
  finitely many stars stay lit" is the conjecture for one tilt at a time; the chart itself only shows c < 10^8.
* The news (checked December 22, 2026): on December 7, 2026 Levent Alpöge (a mathematician at Anthropic) posted 41
  Lean statements, proofs held back, covering a strong form of the abc conjecture over number fields and related
  results (Szpiro, effective Roth and Mordell, Vojta); he and an unnamed colleague worked heavily with the AI Claude.
  On December 12 the proofs went privately to Andrew Sutherland (MIT), whose checks passed (448 checks, standard
  axioms only, after 12 edits that changed no statement; one report notes that for 15 of the 41 statements the checked
  theorems prove named parts of the published statement); a readable version was public by December 16. The
  scrambled names in the files drew criticism, Sutherland says whether the statements match the papers is a separate
  question, and a full write-up has been promised. Also on December 12, OpenAI posted an 82-page abc paper with Lean
  code. In Sutherland's checks, 3 of its 4 abc challenge files passed every check (including the classical conjecture
  and an explicit form). The fourth, on four-term exceptions, failed OpenAI's own statement-comparison tool (two
  versions of it), which Sutherland traces to an auxiliary proof that Lean generated differently in two files, not to
  any statement or definition; two other checkers accept it. One secondary report says a later rerun passed all four;
  we could not confirm it, so read Sutherland's page (math.mit.edu/~drew) before quoting the status. Neither claim has
  been peer reviewed. On screen the reel says only that each "claimed a proof" and that "mathematicians are still
  reading"; the caption adds that both came with Lean code a computer can check. Shinichi Mochizuki's 2012 claim is
  still disputed (pinned comment only). Science named AI's impact on mathematics its 2026 Breakthrough of the Year
  (announced December 17; caption only). If this posts after mid-January, reword "Dec 2026" to "In December 2026" (on
  screen) and drop "just" from the Science line in the caption.

## Caption (paste as-is)

```
Two AI teams say they proved this: a + b = c.

Here's the rule, computed. Take a + b = c with no shared factor and multiply the DIFFERENT primes in a, b and c. For 4 + 9 = 13 that's 2 × 3 × 13 = 78, far bigger than 13, and almost always it's bigger. But 1 + 8 = 9 gives just 2 × 3 = 6. That's a hit.

I checked all 1,519,817,738,182,953 such sums below 100 million and found 8,987 hits. The best ever found (Reyssat, 1987) is 2 + 6,436,341 = 6,436,343, whose primes multiply to just 15,042.

The abc conjecture says that if c must beat its prime product raised to any power above 1, however slightly above, only finitely many sums ever do.

In December 2026, Levent Alpöge and a colleague (working with Claude) and a team at OpenAI each posted a claimed proof. Both came with Lean code a computer can check, and mathematicians are still reading: neither has been peer reviewed. Science just named AI's impact on mathematics its Breakthrough of the Year.

Below 100 there are exactly 6 hits, and 1 + 8 = 9 is one. Can you find the other 5?

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #abcconjecture #numbertheory #ai #mathematics
```

Exactly five hashtags.

## YouTube

Title:

```
Two AI Teams Say They Proved This: a + b = c #shorts
```

Description:

```
The abc conjecture, computed. For a + b = c with no shared factor, multiply the distinct primes of a, b and c (the radical). Almost always it beats c; when it doesn't, that's a hit. 4 + 9 = 13 gives 78; 1 + 8 = 9 gives 6. Below 100: 1,501 sums, 6 hits. Below 100 million: 1,519,817,738,182,953 sums, 8,987 hits. The record (Reyssat, 1987): 2 + 3^10·109 = 23^5, radical 15,042, quality 1.6299. The conjecture (Masser and Oesterlé, 1985): above any quality greater than 1, however slightly, there are only finitely many hits. In December 2026, Levent Alpöge and a colleague (working with Claude) and a team at OpenAI each posted a claimed proof with Lean code; neither has been peer reviewed yet.

#math #abcconjecture #numbertheory #shorts
```

## Pinned comment

```
How to read the sky: every sum a + b = c is a point. Across: its prime product (the radical, rad(abc)), on a log scale. Up: how many times c beats it. Hits sit above the line c = prime product. A sum's tilt is ln c / ln rad(abc) (mathematicians call it the quality), and the beam from the corner at tilt t is exactly the line of quality t. The abc conjecture says that for every ε > 0 only finitely many hits have quality above 1 + ε. Below 100 million the top two are Reyssat's 2 + 3^10·109 = 23^5 (1.6299) and de Weger's 11^2 + 3^2·5^6·7^3 = 2^21·23 (1.6260). Shinichi Mochizuki claimed a proof in 2012; it is still disputed.
```

## Audio

Keep the built-in track: a plink for every star as the count reaches it, higher for a higher tilt (tilt 1.0 is C5,
1.63 is C7), thinning into a soft shimmer when the stars come in crowds; clicks as the repeated primes merge, a dull
thud for 78 > 13 and a chime for the hit; the sums below 100 patter down as they land; a bell and a held high A for
the record, and the same bell 40 cents flat, cut short, for the runner-up. The beam is a sine that glides up with its
tilt (220 Hz at 1.0 to about 440 Hz at 1.627); each star it covers answers with a short falling blip and the
runner-up with a long one. Once the beam is parked, each glint that runs up it touches the record, which answers very
softly with its own note. The news beat adds a low drone that runs on into the hook.

## Replies to expect

* "So is abc proved now?" → Not settled. Two claimed proofs, both with Lean code a computer can check. Alpöge's
  passed an independent check by Andrew Sutherland (MIT). For OpenAI's, 3 of its 4 challenge files passed every check
  he ran, and the fourth failed only a statement-comparison tool, which he traces to an auxiliary proof rather than
  any statement. Whether the Lean statements say exactly what the papers claim is a separate question, and neither has
  been peer reviewed. Mathematicians are still reading.
* "The 'so close' star sits higher. Why isn't it the record?" → Height on the chart is how many times c beats its
  prime product: about 908 times for 121 + 48,234,375 = 48,234,496, against 428 for the record. Tilt compares them as
  a power instead: 48,234,496 = 53,130^1.6260 but 6,436,343 = 15,042^1.6299 (to 4 decimals). That is the steepness of
  the line from the corner, and the record's line is the steepest.
* "What about Mochizuki?" → He claimed a proof in 2012; it is still disputed and not accepted by most experts.
* "Can I find one better than 1.6299?" → Not below 100 million: the search there is exhaustive. The ABC@Home project
  listed every hit with c < 10^18 and Reyssat's 1987 triple is still the best known.
* "Where do 1,501 sums come from?" → For each c there are φ(c)/2 ways to split it into a + b with a < b and no shared
  factor; adding these up for c from 3 to 99 gives 1,501.
* "The other 5?" → Hint: every c is a perfect power.
* "Why log scales?" → c runs over eight orders of magnitude; on log scales the line "quality = t" is a straight ray
  from the corner, which is what the beam is.
