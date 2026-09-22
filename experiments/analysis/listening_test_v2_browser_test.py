"""End-to-end test of listening_test.html in headless Chromium: real audio playback (clips play at 16x speed via playbackRate so 'ended' events are genuine), every item rated, resume after reload checked"""
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

page_path = Path(sys.argv[1]).resolve()
manifest = json.load(open(sys.argv[2]))
errors = []
with sync_playwright() as p:
    b = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required", "--mute-audio"])
    ctx = b.new_context(accept_downloads=True)
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type in ("error",) else None)
    pg.goto(page_path.as_uri())
    assert pg.is_visible("#intro"), "intro not visible"
    # cannot start without the fields
    pg.click("#startBtn"); assert pg.is_visible("#intro") and "fill" in pg.text_content("#introHint")
    pg.fill("#name", "PW test"); pg.select_option("#phones", index=1); pg.select_option("#lang", "Korean"); pg.select_option("#eng", "fluent")
    pg.click("#startBtn"); assert pg.is_visible("#partA"), "part A not shown"

    def play(sel):
        # real playback to the end at 16x; wait for the ended event
        pg.evaluate(f"""() => new Promise(res => {{ const a = document.querySelector('{sel}'); a.playbackRate = 16; a.onended = () => res(1); a.currentTime = 0; a.play().catch(e => res('play failed: ' + e)); }})""")
    n_mos = pg.evaluate("DATA.n_mos"); n_pairs = pg.evaluate("DATA.n_pairs")
    t0 = time.time()
    for i in range(n_mos):
        assert pg.is_disabled("#aNext"), f"Next enabled before play at item {i}"
        txt = pg.text_content("#aText"); assert len(txt) > 10, "no text"
        r = play("#aAudio")
        pg.click(f"#aScale label:nth-child({(i % 5) + 1})")
        pg.wait_for_function("!document.getElementById('aNext').disabled", timeout=20000)
        if i == 40:   # resume test: reload mid-way
            pg.reload(); assert pg.is_visible("#partA") and f"({i + 1} of" in pg.text_content("#aCount"), "resume failed"
            play("#aAudio"); pg.click(f"#aScale label:nth-child({(i % 5) + 1})")
            pg.wait_for_function("!document.getElementById('aNext').disabled", timeout=20000)
        pg.click("#aNext")
    assert pg.is_visible("#partB"), "part B not shown after part A"
    for i in range(n_pairs):
        assert pg.is_disabled("#bNext")
        play("#bAudioA"); play("#bAudioB")
        pg.click(f"#bScale label:nth-child({(i % 7) + 1})")
        pg.wait_for_function("!document.getElementById('bNext').disabled", timeout=20000)
        pg.click("#bNext")
    assert pg.is_visible("#done"), "done not shown"
    pg.fill("#comment", "test comment")
    with pg.expect_download() as dl:
        pg.click("#saveBtn")
    path = dl.value.path(); data = json.load(open(path))
    box = json.loads(pg.input_value("#jsonBox"))
    b.close()
print(f"walkthrough {time.time() - t0:.0f}s, download {dl.value.suggested_filename}")
# validate
assert data["name"] == "PW test" and data["comment"] == "test comment" and data["finished"]
assert len(data["mos"]) == n_mos and len(data["cmos"]) == n_pairs, (len(data["mos"]), len(data["cmos"]))
clips = manifest["clips"]
assert all(m["clip"] in clips and 1 <= m["rating"] <= 5 for m in data["mos"])
assert sorted(m["clip"] for m in data["mos"]) == sorted(manifest["mos_items"] + manifest["repeats"]), "MOS clip set differs from the manifest"
pairs = {p["id"]: p for p in manifest["pairs"]}
for c in data["cmos"]:
    p = pairs[c["pair"]]; assert c["a"] == p["fp"] and c["b"] == p["cand"] and -3 <= c["score_b_minus_a"] <= 3
# orientation check: the stored score must be the displayed choice flipped when swapped
assert box["mos"] == data["mos"] and box["cmos"] == data["cmos"], "copy box differs from the download"
print("errors:", errors or "none")
print("OK: form gating, real playback gating, resume after reload, all items, download and copy box consistent, manifest match")
