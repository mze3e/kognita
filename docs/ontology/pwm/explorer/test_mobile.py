"""Playwright layout checks for the PWM 3D explorer. Not part of CI."""
from pathlib import Path
from playwright.sync_api import sync_playwright

B = Path(__file__).resolve().parent
HTML = B / "pwm-ontology-explorer.html"
IMG = B / "img"
SHOTS = B / "shots"
IMG.mkdir(exist_ok=True)
SHOTS.mkdir(exist_ok=True)
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
VIEWPORTS = [
    (320, 720, "mobile-320"),
    (360, 800, "mobile-360"),
    (390, 844, "mobile-390"),
    (1280, 800, "desktop-1280"),
    (1440, 900, "desktop-1440"),
]
TOOL_IDS = ["searchWrap", "bBack", "bReset", "bSources", "bSpin", "bPresent"]


def overlap(a, b, tol=1):
    return not (a["right"] <= b["left"] + tol or a["left"] >= b["right"] - tol or a["bottom"] <= b["top"] + tol or a["top"] >= b["bottom"] - tol)


def layout_metrics():
    return """(() => {
      const W = window.innerWidth, H = window.innerHeight;
      const de = document.documentElement, b = document.body;
      const box = (el) => {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        const s = getComputedStyle(el);
        return {id: el.id || el.className, text: (el.textContent || '').trim(),
          x: r.x, y: r.y, w: r.width, h: r.height,
          left: r.left, right: r.right, top: r.top, bottom: r.bottom,
          display: s.display, visibility: s.visibility, opacity: parseFloat(s.opacity),
          visible: s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0};
      };
      const ids = ['searchWrap','search','bBack','bReset','bSources','bSpin','bPresent','legendToggle','legend','panel','hint','phint','mobileExitPresent'];
      const tools = ids.map(id => box(document.getElementById(id)));
      const brand = box(document.querySelector('.brand'));
      const header = box(document.querySelector('header'));
      const overflowers = [];
      const all = [header, brand, ...tools].filter(Boolean);
      for (const el of all) {
        if (!el.visible) continue;
        // Ignore chrome parked fully off-screen (closed side panel uses translateX(100%)).
        if (el.left >= W - 1 || el.right <= 1 || el.top >= H - 1 || el.bottom <= 1) continue;
        if (el.right > W + 1 || el.left < -1) overflowers.push({id: el.id, left: el.left, right: el.right, W});
      }
      return {
        W, H,
        spheres: Object.keys(PWM_EXPLORER.inst).map(key => ({key, box: PWM_EXPLORER.sphereScreen(key)})).filter(x => x.box),
        scrollW: Math.max(de.scrollWidth, b.scrollWidth),
        clientW: de.clientWidth,
        subtitle: (document.getElementById('subtitle') || {}).textContent || '',
        presentation: !!(window.PWM_DATA && PWM_DATA.meta && PWM_DATA.meta.presentation),
        touring: window.PWM_EXPLORER.presenting(),
        labels: [...document.querySelectorAll('.lbl, .rel')].map(box).filter(x => x.visible && x.opacity > 0.05),
        chrome: [header, box(document.getElementById('panel')), box(document.getElementById('legend')), box(document.getElementById('legendToggle'))].filter(x => x && x.visible && x.opacity > 0.05 && x.right > 0 && x.left < W && x.bottom > 0 && x.top < H),
        version: window.PWM_DATA && PWM_DATA.meta && PWM_DATA.meta.version,
        classes: window.PWM_DATA && PWM_DATA.meta && PWM_DATA.meta.classes,
        overflowers,
        header, brand,
        tools: Object.fromEntries(tools.filter(Boolean).map(t => [t.id, t])),
        searchWidth: (document.getElementById('search') || {}).getBoundingClientRect ? document.getElementById('search').getBoundingClientRect().width : 0,
        panelWidth: document.getElementById('panel').getBoundingClientRect().width,
        legendDisplay: getComputedStyle(document.getElementById('legend')).display,
        legendToggleDisplay: getComputedStyle(document.getElementById('legendToggle')).display,
        kbdDisplay: getComputedStyle(document.querySelector('.btn kbd')).display
      };
    })()"""


def tool_overlap(info):
    visible = []
    if info.get("brand") and info["brand"]["visible"]:
        visible.append(info["brand"])
    for tid in TOOL_IDS:
        t = info["tools"].get(tid)
        if t and t["visible"]:
            visible.append(t)
    hits = []
    for i, a in enumerate(visible):
        for b in visible[i + 1 :]:
            if overlap(a, b):
                hits.append((a["id"], b["id"], a, b))
    return hits


def run_viewport(p, w, h, name):
    errs, reqs = [], []
    br = p.chromium.launch(args=ARGS)
    pg = br.new_page(viewport={"width": w, "height": h})
    pg.on("console", lambda m: errs.append(("console." + m.type, m.text)) if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: errs.append(("pageerror", str(e))))
    pg.on("request", lambda r: reqs.append(r.url) if not r.url.startswith(("file:", "data:")) else None)
    pg.goto(HTML.as_uri())
    pg.wait_for_timeout(2500)
    if name == "mobile-390":
        pg.screenshot(path=str(IMG / "screenshot-mobile-390.png"))
    pg.screenshot(path=str(SHOTS / f"screenshot-{name}.png"))
    info = pg.evaluate(layout_metrics())
    print(name, {k: info[k] for k in ("W", "H", "scrollW", "clientW", "version", "classes", "presentation", "searchWidth", "legendDisplay", "legendToggleDisplay", "kbdDisplay", "subtitle")})
    if info["overflowers"]:
        print(" overflowers", info["overflowers"])
    hits = tool_overlap(info)
    if hits:
        print(" overlaps", [(a, b) for a, b, *_ in hits])
    pg.evaluate("PWM_EXPLORER.goTo('c:parties')")
    pg.wait_for_timeout(3000)
    details_info = pg.evaluate(layout_metrics())
    print(name, "details labels", [l["text"] for l in details_info["labels"]])
    pg.screenshot(path=str(SHOTS / f"screenshot-{name}-details.png"))
    br.close()
    return {
        "name": name,
        "w": w,
        "h": h,
        "info": info,
        "details_info": details_info,
        "errs": errs,
        "reqs": reqs,
        "hits": hits,
        "overflowers": info["overflowers"],
    }


def main():
    problems = []
    with sync_playwright() as p:
        results = [run_viewport(p, w, h, name) for w, h, name in VIEWPORTS]
    for r in results:
        info = r["info"]
        if r["w"] > 600:
            obstacles = [info["header"], info["tools"]["hint"]]
            for sphere in info["spheres"]:
                for obstacle in obstacles:
                    if (obstacle["visible"] and obstacle["opacity"] > 0.05 and
                        obstacle["right"] > 0 and obstacle["left"] < r["w"] and
                        obstacle["bottom"] > 0 and obstacle["top"] < r["h"] and
                        overlap(sphere["box"], obstacle)):
                        problems.append((r["name"], "sphere/chrome overlap", sphere["key"], obstacle["id"]))
        for state, metrics in (("hub", info), ("details", r["details_info"])):
            labels = metrics["labels"]
            for i, a in enumerate(labels):
                for b in labels[i + 1:]:
                    if overlap(a, b):
                        problems.append((r["name"], state, "label overlap", a.get("text"), b.get("text"), round(a["left"]), round(a["top"]), round(b["left"]), round(b["top"])))
                for b in metrics["chrome"]:
                    if overlap(a, b):
                        problems.append((r["name"], state, "label/chrome overlap", a.get("text"), b.get("id") or b.get("text")))
            if metrics["scrollW"] > metrics["clientW"] + 1 or tool_overlap(metrics):
                problems.append((r["name"], state, "layout overflow or toolbar overlap"))
            if metrics["presentation"] or metrics.get("touring") or metrics["classes"] != 244 or "0.10" not in str(metrics["version"]):
                problems.append((r["name"], state, "mode or counts", metrics.get("presentation"), metrics.get("touring"), metrics.get("version"), metrics.get("classes")))
        if r["w"] > 600 and r["details_info"]["tools"]["hint"]["opacity"] > 0.05:
            problems.append((r["name"], "hint did not fade after navigation"))
        if r["errs"]:
            problems.append((r["name"], "errors", r["errs"]))
        if r["reqs"]:
            problems.append((r["name"], "external requests", r["reqs"]))
        if r["hits"]:
            problems.append((r["name"], "toolbar overlap", [(a, b) for a, b, *_ in r["hits"]]))
        if info["scrollW"] > info["clientW"] + 1:
            problems.append((r["name"], "horizontal scroll", (info["scrollW"], info["clientW"])))
        if r["overflowers"]:
            problems.append((r["name"], "element overflow", r["overflowers"]))
        if info["presentation"]:
            problems.append((r["name"], "not public mode", info["presentation"]))
        if info["classes"] != 244 or "0.10" not in str(info["version"]) or "Draft 0.10" not in info["subtitle"] or "244" not in info["subtitle"]:
            problems.append((r["name"], "counts", (info["version"], info["classes"], info["subtitle"])))
        if r["w"] <= 600:
            if info["legendToggleDisplay"] == "none":
                problems.append((r["name"], "legend toggle hidden on mobile", info["legendToggleDisplay"]))
            if info["kbdDisplay"] != "none":
                problems.append((r["name"], "kbd visible on mobile", info["kbdDisplay"]))
            if info["searchWidth"] > r["w"] + 1:
                problems.append((r["name"], "search too wide", info["searchWidth"]))
            # stacked: tools should be below brand, not overflowing
            if info["legendDisplay"] != "none":
                # default collapsed
                problems.append((r["name"], "legend not collapsed by default", info["legendDisplay"]))
        else:
            # 1280 desktop invariants
            if info["legendToggleDisplay"] != "none":
                problems.append((r["name"], "legend toggle visible on desktop", info["legendToggleDisplay"]))
            if info["legendDisplay"] == "none":
                problems.append((r["name"], "legend hidden on desktop", info["legendDisplay"]))
            if abs(info["searchWidth"] - 270) > 2:
                problems.append((r["name"], "search width changed on desktop", info["searchWidth"]))
            if info["kbdDisplay"] == "none":
                problems.append((r["name"], "kbd hidden on desktop", info["kbdDisplay"]))
            brand, search = info["brand"], info["tools"].get("searchWrap")
            if brand and search and search["visible"]:
                # same row: search to the right of brand, vertical overlap expected
                if search["left"] < brand["right"] - 4:
                    problems.append((r["name"], "toolbar not in one row", (brand, search)))
                if abs(search["top"] - brand["top"]) > 40:
                    problems.append((r["name"], "brand/tools vertically stacked on desktop", (brand["top"], search["top"])))
    if problems:
        print("FAILURES:")
        for pbm in problems:
            print(" ", pbm)
        raise SystemExit(1)
    print("all mobile/desktop layout checks ok")


if __name__ == "__main__":
    main()
