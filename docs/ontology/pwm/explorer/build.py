import json, re
from pathlib import Path

B = Path(__file__).resolve().parent
V = B / 'vendor' / 'three-r147'
vend = ['three.min.js', 'OrbitControls.js', 'CopyShader.js', 'LuminosityHighPassShader.js',
        'EffectComposer.js', 'RenderPass.js', 'ShaderPass.js', 'MaskPass.js', 'UnrealBloomPass.js']
lic = (V / 'LICENSE').read_text(encoding='utf-8').replace('--', '\u2014')
vs = '<!--\nthree.js r147 is included under the MIT License.\n%s\n-->\n' % lic
for f in vend:
  s = (V / f).read_text(encoding='utf-8')
  s = re.sub(r'//# sourceMappingURL=.*', '', s)
  vs += '<script>/* three.js r147 (MIT) %s */\n%s\n</script>\n' % (f, s.replace('</script', '<\\/script'))
d = json.loads((B / 'data.json').read_text(encoding='utf-8'))
t = (B / 'app' / 'template.html').read_text(encoding='utf-8')
data = 'window.PWM_DATA=' + json.dumps(d, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/') + ';'
t = t.replace('<!--VENDOR-->', vs).replace('/*DATA*/', data).replace('/*APP*/', (B / 'app' / 'app.js').read_text(encoding='utf-8'))
(B / 'pwm-ontology-explorer.html').write_text(t, encoding='utf-8')
print(len(t))
