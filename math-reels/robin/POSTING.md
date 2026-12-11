# Posting kit — *If ONE number crosses this line, the Riemann Hypothesis is false.* (Riemann, part 3: Robin's criterion, dark theme, no narration, 30 s)

## Files

* Reel: `output/robin_reel.mp4` — 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: the champions keep
  climbing through the loop point.
* Cover: `output/cover.png` — the hook over the champions hugging the line, with the lens on a 1.7-million-digit
  champion 0.000046 below it.
* Computation: `robsim.py` (a divisor-sum sieve to 10^8 and the champions to two million digits, about 25 s;
  `python build.py <workdir>` runs everything).

## What's on screen (all of it is computed)

Robin's criterion (Guy Robin, 1984): the Riemann Hypothesis is true exactly when every n > 5040 has

    σ(n) < e^γ · n · ln ln n,     e^γ = 1.78107…  (γ is Euler's constant).

The reel scores each number as σ(n) ÷ (n · ln ln n), where σ(n) is the sum of its divisors, and draws the line at
e^γ.

* **12:** σ(12) = 1 + 2 + 3 + 4 + 6 + 12 = 28, ln ln 12 = 0.910, score 28 ÷ (12 × 0.910) = 2.5634: above the line.
* **Small numbers:** from 3 to 5040, exactly 26 numbers cross: 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 20, 24, 30, 36, 48,
  60, 72, 84, 120, 180, 240, 360, 720, 840, 2520, 5040. (2 is left out: ln ln 2 is negative.) 5040 scores 1.7910.
* **Every number up to 100,000,000:** none after 5040 crosses. The closest is 10,080, at 1.7558 (0.0253 below).
* **The champions:** the colossally abundant numbers (6, 12, 60, 120, 360, 2520, 5040, 55,440, 720,720, …), which
  carry the top scores, followed out to 2,000,002 digits (323,277 of them). After 5040 their scores dip to 1.718
  (21,621,600) and then climb back toward the line:

| Champion's size | about 10 digits | 100 digits | 1,000 digits | 10,000 digits | 100,000 digits | 1,000,000 digits |
| --- | --- | --- | --- | --- | --- | --- |
| Below the line by | 0.047 | 0.018 | 0.0042 | 0.0010 | 0.00025 | 0.000062 |

* **The lens** magnifies the close-up vertically until the gap is visible (its zoom is relative to the close-up chart).

## Honesty notes

* Divisor sums are exact integers for every n up to 10^8 (a sieve). The champions' scores come from their prime
  factorisations, σ(n)/n = ∏ (1 − p^−(a+1)) / (1 − 1/p), in double precision; the champions up to 10^8 match the sieve
  exactly.
* "Closer forever" is a theorem (Gronwall, 1913: the top scores come arbitrarily close to e^γ). "Never across" past
  what was computed is not something a computation can show: by Robin's theorem it is the Riemann Hypothesis itself.
  (If the hypothesis were false, infinitely many numbers would cross, and the first one would be a superabundant
  number.)
* The news: on November 20, 2026, Levent Alpöge (an Anthropic mathematician) released a proof of the Riemann
  Hypothesis developed with the AI Claude, about 17 million lines of the proof language Lean. On November 21 the Lean
  FRO and the Mathlib Initiative certified that the theorem proved is the Riemann Hypothesis as Mathlib states it and
  that the proof checks, using several independent proof checkers. There is no human-readable paper yet, and journal
  peer review is still ahead. Since then the proof has been publicly disputed: a critique by J. L. Nielsen argues
  that the Lean archive's key geometric ingredient is trivially true, so that it proves nothing; as of December 10,
  2026 no public reply from Alpöge or the Lean FRO had been found, and others have argued the critique is wrong. The
  reel says the proof "claims no number ever will", which is what it would imply if it stands.

## Caption (paste as-is)

```
If ONE number ever crosses this line, the Riemann Hypothesis is false.

Take any number and add up its divisors. 12: 1+2+3+4+6+12 = 28. Divide by 12 × ln ln 12 and you get its score: 2.56. The line sits at e^γ = 1.78107…

Small numbers cross it: 26 of them, from 3 up to 5040. Then nothing. I checked every number up to 100,000,000: not one more crosses. The closest is 10,080, at 1.7558.

The top scorers creep closer forever. A number with 1,000 digits gets within 0.0042 of the line. One with a million digits: within 0.00006. Closer and closer, never across.

In 1984 Guy Robin proved that "never across" is exactly the Riemann Hypothesis, the $1,000,000 problem about the primes.

On Nov 20, 2026, Levent Alpöge released a proof of the Riemann Hypothesis written with an AI: 17 million lines of Lean, checked by computer. It's now being debated: one critic says the Lean code proves nothing, others disagree, and peer review is still ahead. If it holds, no number will ever cross this line.

Would you have guessed the biggest problem in math hides in adding up divisors? 👇

(Every score up to 100,000,000 computed exactly, plus 323,277 champions out to 2 million digits.)

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #riemannhypothesis #numbertheory #ai #mathematics
```

Exactly five hashtags.

## YouTube

Title:

```
If ONE Number Crosses This Line, the Riemann Hypothesis Is False #shorts
```

Description:

```
Robin's criterion, computed. Score every number n by its divisor sum: σ(n) ÷ (n · ln ln n). The line is e^γ = 1.78107… From 3 to 5040, 26 numbers cross it. After 5040, none does: every number up to 100,000,000 checked (closest: 10,080 at 1.7558). The top scorers (colossally abundant numbers) creep toward the line forever: 0.0042 below at 1,000 digits, 0.00006 below at a million digits. Guy Robin proved in 1984 that no number after 5040 ever crossing is exactly the Riemann Hypothesis. On Nov 20, 2026, Levent Alpöge released an AI-assisted proof of the Riemann Hypothesis, 17 million lines of Lean, certified by the Lean and Mathlib teams but now disputed; peer review is still ahead.

#math #riemannhypothesis #numbertheory #shorts
```

## Pinned comment

```
Why e^γ? In 1913 Gronwall proved that the top scores come arbitrarily close to e^γ = 1.78107… (γ = 0.5772… is Euler's constant), so the line can't be any lower. In 1984 Robin proved the rest: the Riemann Hypothesis is true exactly when nothing after 5040 reaches it, and if it's false, infinitely many numbers cross. The champions are the "colossally abundant" numbers (5040, 55440, 720720, …): the numbers with the most divisors for their size. If anything ever crossed, the first one would be one of their cousins, the superabundant numbers.
```

## Audio

Keep the built-in track: a plink for each divisor of 12 and a chime for their sum; a plink for each number that
crosses (lower as it sits closer to the line) and a bell for 5040; a rising sweep as the count runs to 100 million.
From the champions on, the line is a steady tone and the champion a second tone flat by an amount proportional to its
gap: the two beat against each other, and the beating slows to a standstill as the gap closes.

## Replies to expect

* "Is the proof real?" → it's machine-checked: the Lean and Mathlib teams certified the statement and the proof on
  Nov 21. But it's disputed: a critique argues that a key ingredient in the Lean code is trivially true, and there's
  no human-readable paper yet. Journal peer review is still ahead. Nobody knows yet.
* "Why ln ln n?" → divisor sums grow, very slowly, like e^γ · n · ln ln n at their highest (Gronwall). The score
  measures how close a number gets to that ceiling.
* "Which numbers are the champions?" → the colossally abundant numbers, 2, 6, 12, 60, 120, 360, 2520, 5040, 55440,
  720720, …: products of the smallest primes with exponents that never increase.
* "Doesn't checking to 100 million prove it?" → no: the champions keep creeping closer forever, so no finite check
  can settle it. That's why it needed a proof.
