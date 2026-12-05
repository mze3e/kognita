# PWM 3D Ontology Explorer

A self-contained 3D explorer of the Private Wealth Management ontology, Draft 0.10. Open [pwm-ontology-explorer.html](pwm-ontology-explorer.html) in a browser with WebGL support. No server is needed.

The committed HTML is the public build. Its ontology wording and citations match `pwm.ttl`, including Kognita (KOG) references and the author's talks (AM). Agent governance is a normal area of the ontology and is not labelled proposed.

## Rebuild

From this directory, run:

```sh
pip install rdflib
python3 extract.py
python3 build.py
```

`extract.py` reads `../pwm.ttl`, `../pwm-shapes.ttl` and `../examples/pwm-example.ttl` and writes the gitignored `data.json`. `build.py` inlines three.js, `data.json` and `app/` into `pwm-ontology-explorer.html`.

For the Bank of Singapore team-talk variant, run:

```sh
python3 extract.py --presentation && python3 build.py
```

Presentation mode strips the words Kognita and roadmap from displayed text, drops KOG citations, and labels agent governance as proposed. The public site and committed HTML must use the default build.

## Files

- `app/`: application code and HTML template.
- `extract.py`: ontology data extraction.
- `build.py`: standalone HTML builder.
- `pwm-ontology-explorer.html`: public standalone explorer.
- `README.md`: this guide.
- `img/`: screenshots.
- `vendor/three-r147/`: vendored three.js r147 scripts plus `LICENSE`. `build.py` inlines nine of the scripts (`three.min.js`, `OrbitControls.js`, `CopyShader.js`, `LuminosityHighPassShader.js`, `EffectComposer.js`, `RenderPass.js`, `ShaderPass.js`, `MaskPass.js`, and `UnrealBloomPass.js`) and embeds the MIT license text in the standalone HTML. `Pass.js` stays in the vendor folder but is not inlined, because `EffectComposer.js` already defines `Pass` and `FullScreenQuad`.

three.js r147 is MIT-licensed and vendored inline. The whole npm package is not vendored.

![Explorer overview](img/screenshot-present-1.png)

![Agent governance area](img/screenshot-5-agent-governance.png)

![Mobile layout at 390px](img/screenshot-mobile-390.png)

## Visual checks

Local Playwright checks (not run in CI) live in `test_visual.py` and `test_mobile.py` (320, 360, 390 and 1280 widths). From this directory, with Playwright and its Chromium build installed:

```sh
python3 test_visual.py
```

That regenerates the committed screenshots in `img/` and writes extra shots to the gitignored `shots/` folder.
