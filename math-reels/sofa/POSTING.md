# Posting kit: *Biggest sofa round a corner?* (the moving-sofa problem: a computer carves the sofa and lands on Gerver's, dark theme, no narration, 30 s)

## Files

* Reel: `output/sofa_reel.mp4`: 30.000 s, 1080×1920, 60 fps, H.264 CRF 16, AAC, −14 LUFS. Loops: Gerver's sofa is
  halfway round the corner (45°) at the loop point and keeps turning.
* Cover: `output/cover.png`: the hook over Gerver's sofa mid-turn in the neon hallway, HUD GERVER 1992 | 2.2195 |
  +41.3%.
* Computation: `sofasim.py` (the carving kernel, the optimiser runs, Gerver's sofa from Romik's formulas;
  `python build.py <workdir>` runs everything; from scratch the two optimiser runs take about 10 minutes each).

## What's on screen (all of it is computed)

The moving-sofa problem (Leo Moser, 1966): what is the largest area of a shape that can be moved round a right-angled
corner in a hallway of width 1? The motion is rigid and in the plane (slide and turn, no lifting).

The program computes every sofa the same way: hold the sofa still and move the hallway round it along a turn (the
inner corner's path, angle by angle from 0 to 90°); the sofa is whatever no wall ever touches. Areas are integrals
over 100,000 vertical slices.

* **The square:** it only slides, so it is the overlap of the two arms: area 1.0000.
* **The half-disc:** radius 1, pivoting about the inner corner: π/2 = 1.5708 (carved with 320 checkpoints:
  1.5707965).
* **Hammersley, 1968:** split the half-disc, push the halves 4/π apart, fill the gap with a 4/π × 1 block and bite
  out a half-disc of radius 2/π. While it is built, the HUD's AREA is the exact area of the shape drawn in that
  frame: 1.5708, up to 2.8440 with the block in (π/2 + 4/π), down to 2.2074 with the bite out (each frame's value is
  checked against the formula and, at four moments, against the drawn pixels). Its area is π/2 + 2/π = 2.2074161;
  carved from its motion (the inner corner runs round a circle of radius 2/π in the sofa's frame) the program gets
  2.2074134 at 320 checkpoints. The error falls like 1/checkpoints²: 0.00017 at 40, 0.000043 at 80, 0.000011 at
  160, 0.0000027 at 320 (this ladder uses 1,000,000 slices, so that slicing error doesn't blur its last rung).
  +40.5% vs the half-disc.
* **The carving:** Hammersley's turn at 160 checkpoints with 4 steps between each, 640 wall positions; the screen
  draws one in four, across the slab's width only, so that the lines stay visible. Cyan lines are the outer walls,
  magenta the inner walls and the inner corner's path. The HUD counts the slab down as the walls pass: 3.2732 (the
  slab, 2 + 4/π by 1) to 2.2074, +108.4% to +40.5% vs the half-disc, exact for the walls drawn in each frame.
* **The computer:** the turn is a free path through 320 checkpoints (1,280 checked angles). The program computes
  the carved area and its exact gradient, and L-BFGS-B bends the path to keep more sofa: from Hammersley's path plus
  0.1% noise (2.2003498) to 2.2195224, in 997 steps that each keep more sofa (2,093 area evaluations). The screen
  shows the steps from the first one above Hammersley's 2.2074161 (step 24, 2.2074868) to the last, and the HUD's
  AREA and VS HALF-DISC are exact for the step on screen in each frame. Amber marks area the computer's sofa has
  that the telephone does not (it also gives some up at the ends: net gain 0.0121); the slivers are only a few
  pixels wide, so they carry a soft amber halo.
* **It stops at 2.2195:** the run ends when a fresh restart of the optimiser gains less than 10⁻¹².
* **Gerver, 1992:** built from Romik's formulas (2018): 18 pieces (3 straight, 15 curved), area 2.21953166887,
  matching the published 2.21953166887197. Second method: carving Gerver's own turn at 2,000 and 4,000 angles and
  extrapolating gives the same area to 9 decimals.
* **The chip:** COMPUTER 2.21952, GERVER 2.21953, LARGEST GAP 0.3 PX: the largest distance between the computer's
  outline and Gerver's at 256 px per hallway width, after sliding Gerver's outline 0.0228 along the hallway (where a
  sofa starts along the hallway doesn't matter). The computer's sofa is 3.2267 wide and Gerver's 3.2275, both with
  a notch 0.6643 high (Hammersley's: 3.2732 wide, notch 0.6366).
* **41% more sofa than a half-disc:** 2.21953 ÷ (π/2) − 1 = 41.30% (+41.3% on the HUD).
* **58 years:** from Moser's question (1966) to Baek's posted proof (2024). **119 pages:** the length of that
  preprint.

## Honesty notes

* The computer proves nothing. It finds a good turn among piecewise-linear paths through 320 checkpoints, checked at
  1,280 angles rather than continuously, and it stalls a hair short even of that: laying the same checkpoints on
  Gerver's own turn gives 2.2195283, while the optimiser stops at 2.2195224 (the area has kinks, and L-BFGS-B stalls
  on them). With 160 checkpoints it stops at 2.2195173. "Lands right on it" means the area agrees with Gerver's to
  four decimals and the outline to 0.3 px once slid into place (6.0 px before the slide).
* The optimiser starts from Hammersley's path plus 0.1% Gaussian noise (random seed 2), so its first steps are below
  2.2074; the morph on screen starts at the first step above Hammersley's area.
* The proof: Jineon Baek posted "Optimality of Gerver's Sofa" (arXiv 2411.19826, November 2024, 119 pages). It has
  not been published in a journal; reports through 2026 say it is still under review. The reel says "posted" and
  "still in peer review". If it stands, Gerver's sofa is the largest.
* From September to December 2026 at least three people posted machine-checked formalizations of Baek's argument in
  the Lean proof assistant, at least one of them largely machine-written and not yet reviewed in full by people. They
  report errors and gaps in the paper, which they filled in, and they say none of them break the main theorem. That
  is not journal acceptance,
  so the reel and the caption still say "still in peer review".
* History: Moser posed the problem in 1966 (SIAM Review); Hammersley's sofa is from 1968 (he also proved no sofa can
  exceed 2√2); Gerver found his in 1992 (Geometriae Dedicata), and in 2018 Romik derived it again from differential
  equations and wrote out its turn in explicit formulas (Experimental Mathematics). Those formulas depend on constants
  that have to be found numerically, so Gerver's area has no known closed form. Before Baek, the best proven upper
  bound was 2.37 (Kallus and Romik, 2018).
* The square slides and the half-disc pivots about the corner exactly as drawn; the telephone and the last turn
  follow their exact motions (Hammersley's corner circle; Gerver's turn from Romik's formulas, at a steady rate after
  an ease-in, 45° at the loop point). The glint that runs once round Gerver's outline during the 2024 headline is
  decoration.
* No footage, stills or audio from any TV show; "PIVOT!" is in the caption only.

## Caption (paste as-is)

```
What's the biggest sofa you can move round a corner in a hallway 1 unit wide? No lifting: slide and turn only.

A square: area 1. A half-disc that pivots on the corner: 1.5708. Hammersley's "telephone" (1968): 2.2074.

Then I let a computer carve: hold the sofa still, swing the hallway round it, and cut away everything a wall touches. Told to bend the turn to keep as much sofa as it can, it stopped at 2.2195, right on Gerver's 18-piece sofa from 1992 (2.21953). That's 41% more sofa than the half-disc.

The question was asked in 1966. In 2024 Jineon Baek posted a 119-page proof that nothing beats Gerver's sofa, and it's still in peer review.

Would you have guessed the record-holder looks like an old phone? 👇

PIVOT!

Follow for more: every reel is a real simulation and every number on screen is computed, not drawn.

#math #geometry #movingsofa #optimization #mathematics
```

Exactly five hashtags.

## YouTube

Title:

```
The Biggest Sofa That Fits Round a Corner (a Computer Carves It) #shorts
```

Description:

```
The moving-sofa problem, computed. In a hallway 1 wide, a square gets round the corner with area 1, a pivoting half-disc with π/2 = 1.5708, and Hammersley's 1968 "telephone" with π/2 + 2/π = 2.2074. Flip the picture: hold the sofa still, turn the hallway round it, and cut away whatever a wall touches. A computer then bends the turn (320 checkpoints, L-BFGS-B) to keep as much sofa as it can and stops at 2.2195, right on Gerver's 18-piece sofa from 1992 (2.21953): slid 0.0228 along the hallway (where a sofa starts doesn't matter), its outline is within 0.3 px of Gerver's. That's 41% more than the half-disc. Leo Moser asked the question in 1966; in 2024 Jineon Baek posted a 119-page proof that Gerver's sofa is the biggest, still in peer review.

#math #geometry #movingsofa #shorts
```

## Pinned comment

```
Why check the turn all the way round? Let the computer check only 30 angles and it finds a 2.2209 "sofa", bigger than Gerver's, that passes all 30 checks. Check the same turn at 1,920 angles and it shrinks to 2.2190: it jams between the checkpoints. Before Baek's proof, the best anyone had proved was that no sofa beats 2.37 (Kallus and Romik, 2018); Hammersley had shown 2√2 ≈ 2.83 back in 1968.
```

## Audio

Keep the built-in track: a sine whose pitch follows the AREA counter (1.0000 at 220 Hz up to 2.2195 at 440 Hz,
gliding; it rises higher, softly, while the block is in at 2.8440 and while the slab is carved down from 3.2732,
about 800 Hz at most); a soft rasp whose loudness follows how much area each frame carves away (the bite out of the
block, then the turning hallway); a wooden thunk as the square, the half-disc and the telephone each finish their
turn; a ratchet tick each time the optimiser's AREA counter steps (84 ticks, slowing as it converges); a major chord
when Gerver's outline snaps on; a low bell on 2024; a warm drone under the last turn that loops through the hook.

## Replies to expect

* "Is it proven now?" → not officially yet. Jineon Baek posted a 119-page proof in 2024 that Gerver's sofa is the
  biggest, and it's still in journal peer review. In 2026 several people checked his argument by computer in the
  Lean proof assistant. They report gaps and misprints in the paper, which they filled in, and say none of them break
  it, but that isn't the same as peer review. If it holds, the question from 1966 is answered.
* "So the computer proved it?" → no. It only searched turns through 320 checkpoints and landed on Gerver's sofa
  (2.2195). Finding a great sofa is easy compared with proving nothing beats it: that's what the 119 pages are for.
* "Why not tilt it up on its end?" → the problem is flat: a 2D shape in a 2D hallway, slide and turn only.
* "Why does the computer's sofa sit a bit further down the hallway?" → where a sofa starts doesn't matter, so the
  optimiser drifts a little along the hallway (0.0228 hallway widths). Slid back, its outline is within 0.3 px of
  Gerver's.
* "Friends!" → yes: PIVOT!
