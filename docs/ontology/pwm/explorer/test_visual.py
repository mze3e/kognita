"""Local Playwright visual checks for the PWM 3D explorer. Not part of CI."""
from pathlib import Path
from playwright.sync_api import sync_playwright

B = Path(__file__).resolve().parent
HTML = B / "pwm-ontology-explorer.html"
IMG = B / "img"
SHOTS = B / "shots"
IMG.mkdir(exist_ok=True)
SHOTS.mkdir(exist_ok=True)
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def _browser(p):
    return p.chromium.launch(args=ARGS)


def test_tour():
    errs, reqs = [], []
    with sync_playwright() as p:
        br = _browser(p)
        pg = br.new_page(viewport={"width": 1920, "height": 1080})
        pg.on("console", lambda m: errs.append(("console." + m.type, m.text)) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: errs.append(("pageerror", str(e))))
        pg.on("request", lambda r: reqs.append(r.url) if not r.url.startswith(("file:", "data:")) else None)
        pg.goto(HTML.as_uri())
        pg.wait_for_timeout(3500)
        pg.screenshot(path=str(SHOTS / "screenshot-1-start.png"))
        pos = pg.evaluate("PWM_EXPLORER.screenOf('c:accounts')")
        print("accounts at", pos)
        pg.mouse.click(pos["x"], pos["y"])
        pg.wait_for_timeout(2600)
        print("path after click", pg.evaluate("PWM_EXPLORER.path()"))
        pg.screenshot(path=str(SHOTS / "screenshot-2-accounts.png"))
        pos = pg.evaluate("PWM_EXPLORER.screenOf('k:Account')")
        print("account at", pos)
        pg.mouse.click(pos["x"], pos["y"])
        pg.wait_for_timeout(2600)
        print("path", pg.evaluate("PWM_EXPLORER.path()"))
        pg.screenshot(path=str(SHOTS / "screenshot-3-account-expanded.png"))
        pos = pg.evaluate("PWM_EXPLORER.screenOf('k:Portfolio')")
        print("portfolio at", pos)
        if pos:
            pg.mouse.click(pos["x"], pos["y"])
            pg.wait_for_timeout(2600)
        print("path", pg.evaluate("PWM_EXPLORER.path()"))
        pg.screenshot(path=str(SHOTS / "screenshot-4-portfolio-deeper.png"))
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(1500)
        print("after esc", pg.evaluate("PWM_EXPLORER.path()"))
        pg.keyboard.press("r")
        pg.wait_for_timeout(1500)
        pos = pg.evaluate("PWM_EXPLORER.screenOf('c:agent')")
        pg.mouse.click(pos["x"], pos["y"])
        pg.wait_for_timeout(2600)
        # committed screenshot of the agent governance area (public, not labelled proposed)
        pg.screenshot(path=str(IMG / "screenshot-5-agent-governance.png"))
        pg.click("#search")
        pg.keyboard.type("house view")
        pg.wait_for_timeout(300)
        pg.keyboard.press("Enter")
        pg.wait_for_timeout(2600)
        print("search path", pg.evaluate("PWM_EXPLORER.path()"))
        pg.screenshot(path=str(SHOTS / "screenshot-6-search-house-view.png"))
        pg.keyboard.press("s")
        pg.wait_for_timeout(600)
        pg.screenshot(path=str(SHOTS / "screenshot-7-sources.png"))
        br.close()
    print("external requests", reqs)
    print("errors", errs)
    assert not reqs, reqs
    assert not errs, errs


def test_present():
    errs, reqs = [], []
    with sync_playwright() as p:
        br = _browser(p)
        pg = br.new_page(viewport={"width": 1920, "height": 1080})
        pg.on("console", lambda m: errs.append((m.type, m.text)) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: errs.append(("pageerror", str(e))))
        pg.on("request", lambda r: reqs.append(r.url) if not r.url.startswith(("file:", "data:")) else None)
        pg.goto(HTML.as_uri())
        pg.wait_for_timeout(2500)
        pg.mouse.move(5, 600)
        pg.keyboard.press("p")
        pg.wait_for_timeout(500)
        presenting = pg.evaluate("PWM_EXPLORER.presenting()")
        print("presenting", presenting)
        assert presenting is True
        vis = pg.evaluate("['hint','searchWrap','bBack','bReset','bSources','bSpin','bPresent','bClose','legend'].map(i=>[i,getComputedStyle(document.getElementById(i)).display])")
        print(vis)
        pg.wait_for_timeout(5500)
        pg.screenshot(path=str(IMG / "screenshot-present-1.png"))
        for k in ["ArrowRight", "ArrowRight", "ArrowDown"]:
            pg.keyboard.press(k)
            pg.wait_for_timeout(1800)
            print(k, pg.evaluate("PWM_EXPLORER.path()"))
        pg.wait_for_timeout(3500)
        pg.screenshot(path=str(SHOTS / "screenshot-present-2.png"))
        for k in ["ArrowRight", "ArrowUp"]:
            pg.keyboard.press(k)
            pg.wait_for_timeout(1800)
            print(k, pg.evaluate("PWM_EXPLORER.path()"))
        a = pg.evaluate("PWM_EXPLORER.camera.position.toArray()")
        pg.wait_for_timeout(3000)
        b = pg.evaluate("PWM_EXPLORER.camera.position.toArray()")
        print("drift delta", [round(x - y, 1) for x, y in zip(a, b)])
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(400)
        after_esc = pg.evaluate("PWM_EXPLORER.presenting()")
        print("after Esc presenting", after_esc)
        assert after_esc is False
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(400)
        print("normal-mode Esc path", pg.evaluate("PWM_EXPLORER.path()"))
        pg.click("#bPresent")
        pg.wait_for_timeout(300)
        button_enters = pg.evaluate("PWM_EXPLORER.presenting()")
        print("button enters", button_enters)
        assert button_enters is True
        pg.keyboard.press("p")
        pg.wait_for_timeout(300)
        p_exits = not pg.evaluate("PWM_EXPLORER.presenting()")
        print("P exits", p_exits)
        assert p_exits is True
        br.close()
    print("requests", reqs)
    print("errors", errs)
    assert not reqs, reqs
    assert not errs, errs
    hidden = dict(vis)
    assert hidden["hint"] == "none" and hidden["legend"] == "block"


def test_present_sizes():
    errs = []
    with sync_playwright() as p:
        br = _browser(p)
        for (w, h), shot in [((1920, 1080), "screenshot-present-3.png"), ((1440, 900), "screenshot-present-4.png")]:
            pg = br.new_page(viewport={"width": w, "height": h})
            pg.on("console", lambda m: errs.append((m.type, m.text)) if m.type in ("error", "warning") else None)
            pg.on("pageerror", lambda e: errs.append(("pageerror", str(e))))
            pg.goto(HTML.as_uri())
            pg.wait_for_timeout(2000)
            pg.mouse.move(5, 300)
            pg.keyboard.press("p")
            pg.wait_for_timeout(400)
            for k in ["ArrowRight", "ArrowRight", "ArrowDown"]:
                pg.keyboard.press(k)
                pg.wait_for_timeout(1500)
            pg.wait_for_timeout(5500)
            info = pg.evaluate("""(()=>{const L=document.getElementById('legend').getBoundingClientRect(),P=document.getElementById('panel').getBoundingClientRect(),
              first=document.querySelector('#pbody').firstElementChild.getBoundingClientRect(),pn=document.getElementById('panel');
              return {legend:[L.left,L.top,L.right,L.bottom],legendDisplay:getComputedStyle(document.getElementById('legend')).display,panelLeft:P.left,contentTop:first.top,
              scrollable:pn.scrollHeight>pn.clientHeight,overflow:getComputedStyle(pn).overflowY,path:PWM_EXPLORER.path()}})()""")
            print(w, h, info)
            pg.screenshot(path=str(SHOTS / shot))
            pg.evaluate("document.getElementById('panel').scrollTop=9999")
            print("scrolled", pg.evaluate("document.getElementById('panel').scrollTop"))
            pg.keyboard.press("p")
            pg.wait_for_timeout(300)
            print("normal padding", pg.evaluate("getComputedStyle(document.getElementById('panel')).paddingTop"))
            pg.close()
        br.close()
    print("errors", errs)
    assert not errs, errs


def test_legend():
    errs = []
    with sync_playwright() as p:
        br = _browser(p)
        ctx = br.new_context(viewport={"width": 1920, "height": 1080})
        pg = ctx.new_page()
        pg.on("console", lambda m: errs.append((m.type, m.text)) if m.type in ("error", "warning") else None)
        pg.on("pageerror", lambda e: errs.append(("pageerror", str(e))))
        pg.goto(HTML.as_uri())
        pg.wait_for_timeout(2000)
        R = "(()=>{const r=document.getElementById('legend').getBoundingClientRect(),h=document.getElementById('hint').getBoundingClientRect();return {w:Math.round(r.width),h:Math.round(r.height),right:Math.round(r.right),top:Math.round(r.top),hintBottom:Math.round(h.bottom),hintLeft:Math.round(h.left)}})()"
        d = pg.evaluate(R)
        print("default", d)
        g = pg.locator("#legendGrip").bounding_box()
        x = g["x"] + 7
        y = g["y"] + g["height"] / 2
        pg.mouse.move(x, y)
        pg.mouse.down()
        pg.mouse.move(x - 700, y, steps=10)
        pg.mouse.up()
        pg.wait_for_timeout(200)
        n = pg.evaluate(R)
        print("narrowed", n)
        assert n["w"] < d["w"] - 100, (d, n)
        assert n["w"] >= 320, n
        cam0 = pg.evaluate("PWM_EXPLORER.camera.position.toArray()")
        g = pg.locator("#legendGrip").bounding_box()
        x = g["x"] + 7
        y = g["y"] + g["height"] / 2
        pg.mouse.move(x, y)
        pg.mouse.down()
        pg.mouse.move(x + 500, y, steps=10)
        pg.mouse.up()
        pg.wait_for_timeout(300)
        wd = pg.evaluate(R)
        print("widened", wd)
        assert wd["w"] > n["w"] + 100, (n, wd)
        cam1 = pg.evaluate("PWM_EXPLORER.camera.position.toArray()")
        print("camera moved by drag", [round(a - b, 2) for a, b in zip(cam0, cam1)])
        saved = pg.evaluate("localStorage.getItem('pwmLegendWidth')")
        print("saved", saved)
        assert saved is not None and abs(wd["w"] - int(float(saved))) <= 2, (wd, saved)
        pg.keyboard.press("p")
        pg.wait_for_timeout(300)
        for k in ["ArrowRight", "ArrowRight", "ArrowDown"]:
            pg.keyboard.press(k)
            pg.wait_for_timeout(1500)
        pg.wait_for_timeout(4000)
        print("present", pg.evaluate(R), "panelLeft", pg.evaluate("document.getElementById('panel').getBoundingClientRect().left"))
        pg.screenshot(path=str(SHOTS / "screenshot-legend-wide.png"))
        pg.keyboard.press("p")
        pg.reload()
        pg.wait_for_timeout(1500)
        after = pg.evaluate(R)
        print("after reload", after)
        assert saved is not None and abs(after["w"] - int(float(saved))) <= 2, (after, saved)
        br.close()
    print("errors", errs)
    assert not errs, errs


if __name__ == "__main__":
    test_tour()
    test_present()
    test_present_sizes()
    test_legend()
    print("all visual tests ok")
