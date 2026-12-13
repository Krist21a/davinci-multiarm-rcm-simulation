"""Self-contained, lossless native ECM comparison. No motion or reclassification."""
import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from verify_phase3_native_wall import base, check, native, optics, totals

SUMMARY = native.ROOT/'validation/task/phase3_native_wall_v1/summary.json'
LABELS = {0: '未切', 31: '第三行半切', 63: '正好切通三行', 127: '第四行误切'}
STATES = dict(OPEN='切通', PARTIAL='半切', INTACT='完整', UNKNOWN='未知')
STYLE = """
*{box-sizing:border-box}body{margin:auto;padding:30px 24px 48px;max-width:1220px;
background:#eef2f4;color:#162a39;font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif}
h1{font-size:clamp(25px,3vw,36px);line-height:1.3;margin:6px 0}p{margin:6px 0 12px}
small{font-size:14px;color:#34505b}header small{letter-spacing:.07em;color:#14645e;font-weight:650}
nav{display:flex;align-items:center;gap:12px 18px;flex-wrap:wrap;margin:20px 0 10px}
select,button{padding:8px 16px;border:1px solid #a3b7bf;border-radius:7px;background:#fff;
color:inherit;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#155f63;color:white}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}section[hidden]{display:none}
article{border:1px solid #c7d6dc;border-radius:12px;background:#fff;overflow:hidden}
.heading,.details{padding:12px 18px}.heading{display:flex;align-items:center;justify-content:space-between}
h2{font-size:18px;margin:0}.ok{color:#126656}.failed{color:#9b3416}
svg{display:block;width:100%;background:#13222f}svg image{image-rendering:pixelated}
.rows{display:grid;gap:4px;grid-template-columns:repeat(5,1fr);font-size:14px;margin:6px 0}
.rows span{text-align:center;padding:4px 0;border-radius:4px;white-space:nowrap}
.INTACT{background:#e6eef5}.OPEN{background:#c8ede5;color:#10544d}
.PARTIAL{background:#ffe0ae;color:#783700}.UNKNOWN{background:#facace;color:#7c1930}
footer{padding-top:18px;font-size:14px;color:#34505b}
@media(max-width:750px){body{padding:16px}section{grid-template-columns:1fr}.heading,.details{padding:10px}}
"""


def image_svg(path, digest, title):
    with np.load(optics.verify(path, digest), allow_pickle=False) as z:
        rgb = z['rgb']
    check(rgb.shape == (1920, 2560, 3) and rgb.dtype == np.uint8, 'invalid camera array')
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    encoded = b64encode(buf.getvalue()).decode('ascii')
    return f"""<svg viewBox="1085 845 270 228" role="img" aria-label="{title}">
<image width="2560" height="1920" href="data:image/png;base64,{encoded}"/></svg>"""


def panel(root, case):
    heading = LABELS[case['mask']]
    status = '通过' if case['verified'] else '未通过'
    css = 'ok' if case['verified'] else 'failed'
    header = f'<div class="heading"><h2>{heading}</h2><b class="{css}">{status}</b></div>'
    folder = root/case['name']
    optics.verify(folder/'result.json', case['result_sha256'])
    if not case['acquired']:
        return f'<article>{header}<p>{escape(case["error"])}</p></article>'
    picture = image_svg(folder/'native_review.npz', case['image_sha256'], heading)
    detected = ''.join(f'<span class="{s}">{j} {STATES[s]}</span>' for j, s in enumerate(case['states'], 1))
    trigger = '符合三行条件' if case['candidate'] else '未确认恰好三行'
    old = escape(case['original'][0])
    counts = case['support']['min_deep_nodes']
    return f"""<article>{header}{picture}<div class="details"><b>离线判读 · {trigger}</b>
<div class="rows">{detected}</div><small>原判读 {old}　·　双钳深达 2.50 mm 的最少点数 {counts['psm1']} / {counts['psm3']}</small>
</div></article>"""


def page(root, summary, out):
    doc, batch = base.load(summary), base.load(root/'registration.json')
    check(doc['id'] == batch['stage'] == 'phase3_native_wall_v1'
          and doc['registration_sha256'] == base.sha256(root/'registration.json')
          and doc['protocol'] == batch['native'] and not doc['controller_authorized']
          and [c['name'] for c in doc['cases']] == list(batch['slots'])
          and all(doc[k] == v for k, v in totals(doc['cases']).items()), 'screen mismatch')
    options, sections = [], []
    for i, source in enumerate(doc['protocol']['preloads']):
        group = [c for c in doc['cases'] if c['source'] == source]
        check([c['mask'] for c in group] == list(LABELS)
              and all(batch['slots'][c['name']] == dict(source=source, mask=c['mask']) for c in group),
              'wrong group')
        layer = batch['cases'][group[0]['name']]['layer_m']*1000
        options.append(f'<option value="{i}">第 {i+1} 组 · {layer:.3f} mm · {escape(source)}</option>')
        panels = ''.join(panel(root, case) for case in group)
        hidden = ' hidden' if i else ''
        sections.append(f'<section{hidden}>{panels}</section>')
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 3 原生相机四种试片对照</title><style>{STYLE}</style></head><body>
<header><small>PHASE 3　/　COPPELIASIM　/　原生 ECM</small>
<h1>从切口侧壁区分半切和切通</h1>
<p>通过 {doc['verified']} / {doc['scheduled']}　·　正确识别三行 {doc['accepted']} / {doc['positives']}
　·　误接受 {doc['false_accepts']} / {doc['negatives']}　·　缺失关键证据时拒绝 {doc['refused_ablations']} / {3*doc['positives']}</p>
</header><nav><label>试片厚度 <select id="choice">{''.join(options)}</select></label>
<button id="zoom" aria-pressed="true">切口局部</button><button id="all" aria-pressed="false">完整画面</button></nav>
<p><small>卡片标题为试片预设，图下色块为离线识别的第 1 至 5 行。负例正确拒绝也计为通过。</small></p>
{''.join(sections)}
<footer>画面来自仿真相机的原始 RGB 像素，点击上方按钮可切换显示范围。每个实例预设一种连接状态并在固定牵拉下演化。剪刀保持闭合停放。结果仅用于复核光学判据，未接入控制器。</footer>
<script>
const choice=document.getElementById('choice'),zoom=document.getElementById('zoom'),all=document.getElementById('all');
choice.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==Number(choice.value));
function display(whole){{
 document.querySelectorAll('svg').forEach(v=>v.setAttribute('viewBox',whole?'0 0 2560 1920':'1085 845 270 228'));
 all.setAttribute('aria-pressed',whole);zoom.setAttribute('aria-pressed',!whole);
}}
zoom.onclick=()=>display(false);all.onclick=()=>display(true);choice.onchange();
</script></body></html>"""
    with out.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(html+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--summary', type=Path, default=SUMMARY)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    page(args.root, args.summary, args.out)
