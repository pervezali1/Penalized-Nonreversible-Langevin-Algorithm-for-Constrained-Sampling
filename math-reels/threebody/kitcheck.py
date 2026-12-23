"""Check the posting kit against the sim: every number POSTING.md quotes is recomputed here from tb.json and must
appear in the kit exactly as formatted below.
    python kitcheck.py <workdir>"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def fl1(x):
    """Floored to 0.1, as the HUD shows times."""
    return f"{math.floor(x * 10 + 1e-7) / 10:.1f}"


def r(x, k):
    return f"{x:.{k}f}"


def thousands(n):
    return f"{n:,}"


def main(work):
    j = json.load(open(f"{work}/tb.json"))
    kit = open(f"{HERE}/POSTING.md").read()
    caption = kit.split("## Caption")[1].split("```")[1]
    h, n, m, fs, cv, dop = j["hero"], j["nudged"], j["map"], j["fine_sample"], j["coef_variant"], j["dop853"]
    sweep = {row["nudge"]: row for row in j["sweep"]}
    st = j["steps"]
    ag = m["agree"]
    checks = []

    def need(text, why):
        checks.append((text, why))

    # the story run
    need(f"{thousands(h['steps'])} steps to t = 80", "hero steps")
    assert h["energy_err"] < 5e-9 and round(h["energy_err"] * 1e9) == 5
    need("5 parts in a billion", "hero energy")
    need(f"event at t = {r(n['escape']['t'], 3)}", "nudged escape, 3 decimals")
    need(f"is shown as t = {fl1(n['escape']['t'])}", "nudged escape as shown")
    cl = h["close"]
    assert (h["n_close"], h["n_close_before_escape"], h["n_close_below_001"]) == (40, 20, 28)
    need("40 by t = 80, 20 of them before the ejection, 28 closer than 0.01", "close-pass counts")
    recs, best = [], 1.0
    for c in cl:
        if c["d"] < best:
            best = c["d"]
            recs.append((f"{c['d']:.4f}", fl1(c["t"])))
    assert recs == [("0.0097", "1.8"), ("0.0085", "8.7"), ("0.0004", "15.8")], recs
    need(f"{recs[0][0]} (t = {recs[0][1]}), {recs[1][0]} (t = {recs[1][1]})", "CLOSEST records")
    cb = h["closest"]
    need(f"{cb['d']:.6f} apart at t = {r(cb['t'], 3)} (shown as {cb['d']:.4f} at t = {fl1(cb['t'])})", "closest")
    # the ejection and the pair
    need(f"escape test at t = {r(h['escape']['t'], 3)}", "hero escape")
    p = h["pair"]
    need(f"e = {r(p['e'], 3)} (a = {r(p['a'], 3)}, period {r(p['P'], 3)})", "pair orbit")
    need(f"between {r(p['e_after_min'], 4)} and {r(p['e_after_max'], 4)} from the ejection", "pair e range")
    assert math.floor(p["e_after_min"] * 1e4) / 1e4 == 0.9886 and p["e_after_max"] < 0.98875
    # the nudge
    need(f"Sun 4 is thrown out instead, at t = {r(n['escape']['t'], 3)} (shown OUT AT t = {fl1(n['escape']['t'])};",
         "nudged escape")
    need(f"the original OUT AT t = {fl1(h['escape']['t'])})", "original as shown")
    sp = j["split"]
    need(f"0.001 at\n  t = {r(sp['0.001'], 3)}, 0.01 at {r(sp['0.01'], 3)}, 0.1 at {r(sp['0.1'], 3)} and 0.5 at "
         f"{r(sp['0.5'], 3)}", "twin split")
    assert all(v["sun"] == 3 for v in st["hero"].values()) and all(v["sun"] == 4 for v in st["nudged"].values())
    need(f"sun 3 at t = {r(st['hero']['0.005']['t'], 3)}, sun 4 at t = {r(st['nudged']['0.005']['t'], 3)}",
         "half step")
    # the map
    assert (m["nx"], m["ny"], m["universes"]) == (540, 450, 243000)
    need("540 × 450 grid", "grid")
    need(f"y from {m['y_top']:.2f} down\n  to {m['y_bottom']:.2f}".replace("-", "\u2212"), "window y")
    assert (m["x_lo"], m["x_hi"]) == (-7.5, 6.5) and abs(m["cell"] - 14 / 539) < 1e-15
    need(f"spacing 14/539 = {r(m['cell'], 3)} (BLOCK WIDTH {r(m['cell'], 3)};", "block width")
    cnt = m["counts"]
    for k, lab in enumerate(("SUN 3 OUT", "SUN 4 OUT", "SUN 5 OUT", "CAN'T CALL")):
        need(f"| {thousands(cnt[k])} | {lab} {m['pct_int'][k]}%", f"table row {k}")
    need(f"| {thousands(cnt[4])} | {m['pct_int'][4]}% (navy)", "table navy")
    assert sum(m["pct_int"]) == 100 and m["disagree"] + m["gate_only"] == cnt[3]
    need(f"disagree ({thousands(m['disagree'])}) or fail the energy check ({thousands(m['gate_only'])})", "white split")
    need(f"CAN CALL {m['called_pct_int']}% is {thousands(m['called'])} of 243,000 ({m['called_pct']}%)", "can call")
    need(f"same sun in {thousands(ag['quick_same_n'])} of {thousands(ag['quick_n'])} quick ejections", "quick")
    need(f"before t = 30: {m['agree_int'][0]}%) and in {thousands(ag['slow_same_n'])}\n  of "
         f"{thousands(ag['slow_n'])} slow ones (t = 30 or later: {m['agree_int'][1]}%)", "slow")
    sc = m["start_cell"]
    need(f"centre ({sc['x']:.4f}, {sc['y']:.4f})", "start cell")
    assert abs(sc["x"] - 1.0) < m["cell"] / 2 and abs(sc["x"] - 1.0001) < m["cell"] / 2 and abs(sc["y"] - 3) < m["cell"] / 2
    need(f"({m['cell']:.5f} / 0.0001 = {m['cell'] / 1e-4:.1f})", "nudge vs block")
    assert round(m["cell"] / 1e-4, -1) == 260
    b5 = m["block5"]
    need(f"{b5[0]} sun-3, {b5[1]} sun-4, {b5[2]} sun-5, {b5[3]} can't-call and {b5[4]} still-dancing", "block5")
    assert sc["cls"] == 4 and sc["passA"]["sun"] is None and sc["passB"]["sun"] == 4
    need(f"throws out sun 4 at t = {r(sc['passB']['t'], 1)})", "start cell pass B")
    need(f"Universes {math.hypot(sc['x'] - 1.0, sc['y'] - 3.0):.3f} apart", "start cell offset")
    need(f"in {thousands(m['only_one_resolved'])} of the {thousands(cnt[4])} the other run", "only one resolved")
    # the finer-step sample
    assert fs["n"] == 2400 and fs["h"] == [0.01, 0.005]
    pf, pm = fs["pct1_fine"], fs["pct1_map"]
    need(f"{pf[0]}% of them can be\n  called, {pf[1]}% can't and {pf[2]}% are still dancing, against {pm[0]}%, "
         f"{pm[1]}% and {pm[2]}%", "fine vs map")
    need(f"(the full map: {m['called_pct']}%, {m['pct'][3]}% and {m['pct'][4]}%)", "full map tenths")
    need(f"{fs['cant_to_called']} of their {fs['cant_map']} can't-call universes become callable", "white to called")
    need(f"of their {thousands(fs['coloured_map'])}\n  coloured ones, {thousands(fs['coloured_same'])} keep their colour, "
         f"{fs['coloured_other']} switch to another colour, {fs['coloured_white']} turn white and {fs['coloured_navy']} navy",
         "coloured fate")
    need(f"white shrinks from {fs['pct_int_map'][1]}% to {fs['pct_int_fine'][1]}% of them", "pinned comment")
    need(f"{fs['cant_to_called']} of their {fs['cant_map']} white ones become callable, while "
         f"{thousands(fs['coloured_same'])} of\n  their {thousands(fs['coloured_map'])} coloured ones keep their colour. "
         f"But {pf[1]}% stay white", "reply")
    # the sweep
    small = [row for k, row in sweep.items() if abs(k) <= 1e-7]
    assert len(small) >= 12 and all(row[s]["sun"] == 3 and 61.5 < row[s]["t"] < 63.5 for row in small for s in ("0.01", "0.005"))
    need("every nudge of 10^−7 or less\n  still throws out sun 3 between t = 61.5 and 63.5 at both steps", "small nudges")
    mid = [row for k, row in sweep.items() if 1e-6 <= abs(k) <= 1e-2]
    assert len(mid) == 10
    for row in mid:
        a, b = row["0.01"], row["0.005"]
        assert a["sun"] != b["sun"] or a["sun"] != 3 or abs(a["t"] - h["escape"]["t"]) > 1.0, row
    for k in (-0.001, -0.01):
        a, b = sweep[k]["0.01"], sweep[k]["0.005"]
        assert a["sun"] == b["sun"] == 3 and r(a["t"], 1) == r(b["t"], 1)
    need(f"(t = {r(sweep[-0.001]['0.01']['t'], 1)} for\n  −0.001, t = {r(sweep[-0.01]['0.01']['t'], 1)} for −0.01)",
         "mid nudges")
    mm = sweep[-0.0001]
    assert min(mm["0.01"]["t"], mm["0.005"]["t"], cv["minus"]["0.01"]["t"]) > 120
    need(f"(sun 3 at t = {r(mm['0.01']['t'], 1)} at step 0.01, sun 4 at t = {r(mm['0.005']['t'], 1)} at step 0.005;",
         "minus nudge")
    assert (mm["0.01"]["sun"], mm["0.005"]["sun"], cv["minus"]["0.01"]["sun"], cv["minus"]["0.005"]["sun"]) == (3, 4, 3, None)
    assert round(abs(cv["delta_w0"]) * 1e15) == 4
    need(f"about 4 × 10^−15, sun 3 at t = {r(cv['minus']['0.01']['t'], 1)} and still dancing at\n  t = 300)",
         "coefficient variant")
    need(f"(sun 3 at t = {r(cv['hero']['0.01']['t'], 3)}, sun 4 at t = {r(cv['nudged']['0.01']['t'], 3)})",
         "variant story + twin")
    # the second method
    dh, dn = dop["hero"], dop["nudged"]
    assert dh["n_close_before_cut"] == 13 and dh["max_dt_close"] < 9e-4 and round(dh["max_rel_dd_close"] * 1e4) == 3
    need(f"{dh['n_close_before_cut']} close passes before t = {fl1(dh['t_cut'])}", "dop passes")
    best_d = min(dh["close"], key=lambda c: c[2])
    need(f"({best_d[2]:.6f} at t = {r(best_d[0], 3)})", "dop closest")
    need(f"throws out sun 3 near t = {r(dh['t_esc'], 1)}", "dop escape")
    assert dh["who"] == 0 and dn["who"] == 1
    need(f"throws out sun 4 at\n  t = {r(dn['t_esc'], 3)}", "dop nudged")
    c4, c4n = dh["comp4"], dn["comp4"]
    need(f"gives {c4['n_close']} passes, {c4['n_below_001']} below 0.01,\n  {int(c4['n_before_escape'])} before the ejection, "
         f"the closest {c4['closest']:.6f}, e = {r(c4['e'], 4)} and sun 3 out at t = {r(c4['t_esc'], 3)}", "4th order")
    need(f"sun 4\n  out at t = {r(c4n['t_esc'], 3)}", "4th order nudged")
    # caption and descriptions
    need(f"(one just {cb['d']:.4f} apart)", "caption closest")
    need(f"After {h['n_close_before_escape']} close passes", "caption passes")
    need(f"{thousands(m['universes'])} starting spots for sun 3", "caption map")
    need(f"agree who is thrown out ({m['called_pct_int']}%). White means they disagree or lose accuracy "
         f"({m['pct_int'][3]}%). Navy means at least one run is still dancing at t = 300 ({m['pct_int'][4]}%)", "caption pct")
    assert m["called_pct_int"] + m["pct_int"][3] + m["pct_int"][4] == 100
    assert "—" not in caption and "every starting spot" not in kit
    flat = " ".join(kit.split())                              # line wrapping in the kit doesn't matter
    missing = [(why, text) for text, why in checks if " ".join(text.split()) not in flat]
    for why, text in missing:
        print("MISSING", why, repr(text))
    assert not missing
    print(f"kit check: {len(checks)} quoted numbers match tb.json")


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
