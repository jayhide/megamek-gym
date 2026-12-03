"""The training inspector page driven in a real browser (Playwright + Chromium; skipped when
either is missing): every control — step keys / buttons / slider / chart, hex hover and pin,
every overlay, the channel gallery, the game selector — runs without a page error, and the
numbers on screen are the record's.  Covers the mode stage (jump_mode="action") and the
auxiliary-head overlay, light and dark.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

pw = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("training_inspector", ROOT / "tools/viewer/training_inspector.py")
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)

from tests.test_training_inspector import _checkpoint  # noqa: E402


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    variants = [
        {"enemy_reach_channels": True},
        {"jump_mode": "action", "rl_unit": "Jenner JR7-D", "opponent_unit": "Jenner JR7-D"},
        {"enemy_reach_channels": True, "aux_enemy_coef": 0.1},
    ]
    return [ti.Inspector(str(_checkpoint(tmp_path_factory, **kw))).play(5, "sample") for kw in variants]


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # browser build not installed
            pytest.skip(f"chromium not available: {str(e)[:120]}")
        yield b
        b.close()


@pytest.fixture(params=["light", "dark"])
def page(request, browser, games, tmp_path):
    path = tmp_path / "page.html"
    path.write_text(ti.build_html(games))
    ctx = browser.new_context(viewport={"width": 1500, "height": 1000}, color_scheme=request.param)
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(path.as_uri())
    pg.errors = errors
    yield pg
    assert not errors, errors
    ctx.close()


def _arr(s, dtype):
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


def _sgn(v, d=3):
    return ("+" if v >= 0 else "") + f"{v:.{d}f}"


def _step_no(page) -> int:
    return int(re.search(r"decision (\d+)", page.inner_text("#stepLabel")).group(1))


def test_stepping_and_numbers(page, games):
    g = games[0]
    n = len(g["steps"])
    assert n >= 2 and _step_no(page) == 1
    assert _sgn(g["steps"][0]["value"]) in page.inner_text("#tiles")
    page.keyboard.press("ArrowRight")
    assert _step_no(page) == 2
    s = g["steps"][1]
    tiles = page.inner_text("#tiles")
    for key in ("value", "return", "advantage", "reward"):
        assert _sgn(s[key]) in tiles
    assert f"{s['logprob']:.4f}" in page.inner_text("#chosen")
    hx, w = s["action"][0], g["board"]["w"]
    assert f"hex ({hx % w},{hx // w})" in page.inner_text("#chosen")
    assert f"{s['n_legal_hexes']} hexes" in page.inner_text("#chosen")
    assert _sgn(s["reward"]) in page.inner_text("#reward")
    page.keyboard.press("ArrowLeft"); page.keyboard.press("ArrowLeft")
    assert _step_no(page) == 1                      # clamped at the first decision
    page.click("#next"); assert _step_no(page) == 2
    page.click("#prev"); assert _step_no(page) == 1
    page.locator("#slider").fill(str(n - 1)); assert _step_no(page) == n
    assert "Game over" in page.inner_text("#events")
    box = page.locator("#chart").bounding_box()
    page.mouse.click(box["x"] + 50, box["y"] + box["height"] / 2)   # left end of the timeline
    assert _step_no(page) == 1
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert page.is_visible("#tip") and "V(s)" in page.inner_text("#tip")


def test_hover_pin_and_table(page, games):
    g = games[0]; s = g["steps"][0]; w = g["board"]["w"]
    dm = _arr(s["dest_mask"], np.uint8); p = _arr(s["dest_p"], np.float32)
    legal = int(np.flatnonzero(dm)[0]); illegal = int(np.flatnonzero(dm == 0)[0])
    page.hover(f'#net polygon.hex[data-i="{legal}"]')
    tip = page.inner_text("#tip")
    assert page.is_visible("#tip") and f"({legal % w},{legal // w})" in tip and "legal" in tip
    page.hover(f'#board polygon.hex[data-i="{illegal}"]')
    assert "masked" in page.inner_text("#tip")
    page.click(f'#net polygon.hex[data-i="{legal}"]')
    pin = page.inner_text("#pin")
    assert f"flat index {legal}" in page.inner_text("#pinNote")
    assert len(page.query_selector_all("#pin table tr")) == len(g["channels"]) + 1
    obs = _arr(s["obs"], np.float32)
    reach = [c["name"] for c in g["channels"]].index("MP used")
    assert f"{obs[g['obs_size'] + reach * len(dm) + legal]:.3f}" in pin
    page.keyboard.press("Escape")
    assert "Click a hex" in page.inner_text("#pin")
    rows = page.locator("#top tr.click")
    assert rows.count() >= min(8, int(dm.sum()))
    top = int(p.argmax())
    assert f"({top % w},{top // w})" in rows.nth(0).inner_text()
    rows.nth(0).click()
    assert f"flat index {top}" in page.inner_text("#pinNote")
    page.click(f'#board polygon.hex[data-i="{top}"]')            # clicking the pinned hex unpins
    assert page.inner_text("#pinNote") == ""


def test_overlays_gallery_and_games(page, games):
    for k, g in enumerate(games):
        page.select_option("#gameSel", str(k))
        assert g["meta"]["rl_unit"] in page.inner_text("#meta")
        values = page.eval_on_selector_all("#overlay option", "os => os.map(o => o.value)")
        assert ("aux" in values) == g["meta"]["has_aux"]
        assert sum(v.startswith("c") for v in values) == len(g["channels"])
        for v in values:
            page.select_option("#overlay", v)
            assert page.inner_text("#overlayDesc")
        for _ in g["steps"][1:]:
            page.keyboard.press("ArrowRight")
        assert _step_no(page) == len(g["steps"])
        minis = page.locator("#gallery .mini")
        assert minis.count() == len(g["channels"])
        minis.nth(1).click()
        assert page.input_value("#overlay") == "c1" and "Channel 1" in page.inner_text("#overlayDesc")
        assert len(page.query_selector_all("#base .f")) >= 60
    jump = games[1]
    page.select_option("#gameSel", "1")
    assert re.search(r"by (ground|jump)", page.inner_text("#chosen"))
    hx = jump["steps"][0]["action"][0]
    page.click(f'#net polygon.hex[data-i="{hx}"]')
    assert re.search(r"(ground|jump) \(p ", page.inner_text("#pin"))
    page.select_option("#gameSel", "2"); page.select_option("#overlay", "aux")
    assert "Aux head" in page.inner_text("#chosen") and "Auxiliary" in page.inner_text("#overlayDesc")


def _mek_state(cur, mx):
    """MegaMek's four damage steps (WidgetUtils.setAreaColor)."""
    r = cur / mx
    return "gone" if r <= 0 else "crit" if r <= 0.25 else "dmg" if r <= 0.75 else "ok"


def test_armor_diagram(page, games):
    """Every unit card draws the per-location diagram, and its numbers and damage steps are the record's."""
    g = games[0]
    parts = {"front": ("armor", "armor_max"), "rear": ("rear", "rear_max"), "internal": ("internal", "internal_max")}
    for t in sorted({0, len(g["steps"]) // 2, len(g["steps"]) - 1}):
        page.locator("#slider").fill(str(t))
        units = g["steps"][t]["units"]
        assert page.locator("#units svg.mek").count() == len(units)
        for u in units:
            svg = page.locator(f'#units svg.mek[data-unit="{u["id"]}"]')
            assert svg.locator("polygon").count() == 19          # 8 front, 3 rear, 8 internal
            assert f"Heat {u['heat']}" in svg.text_content()
            assert svg.locator("rect.cell.on").count() == min(30, max(0, u["heat"]))
            for loc in u["locs"]:
                dead = loc["internal_max"] > 0 and loc["internal"] <= 0
                for grp, (ck, mk) in parts.items():
                    if grp == "rear" and loc["loc"] not in ("CT", "LT", "RT"):
                        continue
                    pid = f"{grp}-{loc['loc']}"
                    assert svg.locator(f'[data-val="{pid}"]').text_content() == ("×" if dead else str(loc[ck]))
                    assert svg.locator(f'[data-part="{pid}"]').get_attribute("data-state") == _mek_state(loc[ck], loc[mk])
    # Hover names the location and gives current / original points.
    u = g["steps"][len(g["steps"]) - 1]["units"][0]
    ct = next(l for l in u["locs"] if l["loc"] == "CT")
    page.locator(f'#units svg.mek[data-unit="{u["id"]}"] [data-part="rear-CT"]').hover()
    tip = page.inner_text("#tip")
    assert "CT" in tip and "rear armor" in tip and f"{ct['rear']} / {ct['rear_max']}" in tip
    # The damage steps and the destroyed mark on a constructed unit (a random-weight game may not reach them).
    assert page.evaluate("[[0,10],[2,10],[2.5,10],[3,10],[7.5,10],[8,10],[10,10]].map(a => mekState(a[0], a[1]))") == \
        ["gone", "crit", "crit", "dmg", "dmg", "ok", "ok"]
    html = page.evaluate("""() => { const L = (loc, a, r, i) => ({ loc, armor: a, armor_max: 10, rear: r, rear_max: r ? 4 : 0, internal: i, internal_max: 8 });
        return mekDiagram({ id: 9, name: "x", heat: 40, locs: [L("HD", 9, 0, 3), L("CT", 5, 4, 8), L("RT", 0, 0, 0), L("LT", 2, 1, 8),
                                                              L("RA", 0, 0, 0), L("LA", 10, 0, 8), L("RL", 10, 0, 8), L("LL", 10, 0, 2)] }); }""")
    page.evaluate("h => { document.getElementById('units').innerHTML = h; }", html)
    svg = page.locator("#units svg.mek")
    assert svg.locator('[data-val="front-RT"]').text_content() == "×" and svg.locator('[data-val="rear-RT"]').text_content() == "×"
    assert svg.locator('[data-part="internal-RT"]').get_attribute("data-state") == "gone"
    assert svg.locator('[data-part="front-LT"]').get_attribute("data-state") == "crit"
    assert svg.locator('[data-part="front-CT"]').get_attribute("data-state") == "dmg"
    assert svg.locator('[data-part="internal-LL"]').get_attribute("data-state") == "crit"
    assert svg.locator("rect.cell.on").count() == 30                # heat above the bar's 30 cells fills it


def test_armor_geometry_is_megameks():
    """The page's polygons are MekMapSet.java's arrays plus its group translations (needs the sibling megamek checkout)."""
    import json
    import re
    src = ROOT.parent / "megamek/megamek/src/megamek/client/ui/widget/mapset/MekMapSet.java"
    if not src.exists():
        pytest.skip("no ../megamek checkout")
    java = src.read_text()
    tmpl = (ROOT / "tools/viewer/training_inspector_page.html.tmpl").read_text()
    mek = json.loads(re.search(r"^const MEK = (\{.*\});$", tmpl, re.M).group(1))

    def poly(field):
        m = re.search(r"Polygon\s+%s\s*=\s*new Polygon\(\s*new int\[]\s*\{([^}]*)}\s*,\s*new int\[]\s*\{([^}]*)}" % field, java)
        xs, ys = ([int(v) for v in grp.split(",") if v.strip()] for grp in m.groups())
        return list(zip(xs, ys))

    fields = {"front": (7, 18, dict(HD="head", CT="centralTorso", LT="leftTorso", RT="rightTorso", LA="leftArm", RA="rightArm",
                                    LL="leftLeg", RL="rightLeg")),
              "rear": (19, 20, dict(CT="rearCentralTorso", LT="rearLeftTorso", RT="rearRightTorso")),
              "internal": (6, 42, dict(HD="intStHead", CT="inStCentralTorso", LT="inStLeftTorso", RT="inStRightTorso", LA="inStLeftArm",
                                       RA="inStRightArm", LL="inStLeftLeg", RL="inStRightLeg"))}
    for grp, (dx, dy, names) in fields.items():
        assert set(mek[grp]) == set(names)
        for loc, field in names.items():
            want = " ".join(f"{x + dx},{y + dy}" for x, y in poly(field))
            assert mek[grp][loc]["p"] == want, (grp, loc)
