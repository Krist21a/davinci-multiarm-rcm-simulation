"""Browse the native ECM frames from both the real simulated bite and the matched preset."""
import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import verify_phase3_shadow_cut as audit
from verify_phase3_shadow_cut import base, check, optics, run
from view_phase3_native_wall import STATES

SUMMARY = run.ROOT/'validation/task/phase3_shadow_cut_v1/summary.json'
CSS = """
*{box-sizing:border-box}body{max-width:1320px;margin:auto;background:#f1f4f4;color:#173142;
font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;padding:30px 4vw 54px}
h1{font-size:clamp(25px,3.4vw,38px);line-height:1.3;margin:6px 0 10px}h2{margin:0;font-size:18px}
p{margin:7px 0}small{font-size:14px;color:#406172}header small{color:#086359;font-weight:650;letter-spacing:.08em}
header{border-bottom:1px solid #bccdcf;padding-bottom:12px}nav{display:flex;align-items:center;
gap:10px 20px;flex-wrap:wrap;margin:18px 0}select,button{border:1px solid #9baeb5;border-radius:7px;
padding:7px 12px;background:#fff;color:inherit;cursor:pointer;font:inherit}
button[aria-pressed=true]{background:#155f63;color:white}section[hidden]{display:none}
.metrics,.views{display:grid;gap:14px;margin:12px 0}.metrics{grid-template-columns:repeat(4,1fr)}
.metrics div{padding:12px 16px;background:#fff;border-top:3px solid #397d7d;border-radius:6px}
strong{font-size:20px;display:block}.views{grid-template-columns:1fr 1fr}
figure{margin:0;background:#fff;border:1px solid #c5d6d7;border-radius:10px;overflow:hidden}
figcaption{padding:10px 16px}svg{display:block;width:100%;max-height:390px;background:#13222f}
svg image{image-rendering:pixelated}figure.primary{border:2px solid #00756a}
.row{display:flex;flex-wrap:wrap;gap:5px;margin-top:7px}.row span{padding:3px 7px;border-radius:4px;font-size:14px}
.INTACT{background:#e6eef5}.OPEN{background:#d1efe6;color:#14574e}.PARTIAL,.UNKNOWN{background:#fee2c6;color:#853a04}
footer{margin-top:22px;border-top:1px solid #bacfd2;padding-top:12px}em{font-style:normal;color:#99460c}
@media(max-width:800px){body{padding:16px}.views{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}}
"""


def states(record):
    return '<div class="row">'+''.join(
        f'<span class="{s}">{i} {STATES[s]}</span>' for i, s in enumerate(record['states'], 1))+'</div>'


def figure(path, pin, title, note, wall=None, work=False, primary=False):
    width, height = (1280, 960) if work else (2560, 1920)
    with np.load(optics.verify(path, pin), allow_pickle=False) as f:
        rgb = f['rgb']
    check(rgb.shape == (height, width, 3) and rgb.dtype == np.uint8, 'invalid frame')
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='PNG')
    source = b64encode(buf.getvalue()).decode('ascii')
    crop = '555 153 426 298' if work else '1085 845 270 228'
    svg = (f'<svg viewBox="{crop}" data-crop="{crop}" data-full="0 0 {width} {height}" '
           f'role="img" aria-label="{escape(title)}"><image width="{width}" height="{height}" '
           f'href="data:image/png;base64,{source}"/></svg>')
    return (f'<figure class="{"primary" if primary else ""}"><figcaption><h2>{title}</h2>'
            f'<small>{note}</small>{states(wall) if wall else ""}</figcaption>{svg}</figure>')


def panel(root, native_root, case, preset):
    if 'first' not in case:
        return '<p>预演未通过，未执行首刀。</p>'
    name, first = case['name'], case['first']
    folder = root/name
    result = base.load(optics.verify(folder/'result.json', first['result_sha256']))
    record = base.load(optics.verify(folder/'run.json', first['run_sha256']))
    check(result['run_sha256'] == first['run_sha256'] and record['slot'] == name
          and preset['source'] == name and preset['mask'] == 63, 'mismatched preparation')
    after = case['observations'].get('006_review')
    if not after or 'wall' not in after:
        return '<p>没有有效的首刀复核，停止原因 '+escape(str(first['reason']))+'</p>'
    before = case['observations']['002_review']
    for phase, row in [('002_review', before), ('006_review', after)]:
        check(record['captures'][phase]['sha256'] == row['frame_sha256']
              and record['wall_observations'][phase]['wall'] == row['wall'], 'shadow input drift')
    support = first['support']
    deep = support['min_deepest_mm']
    actual = after['wall']
    old = escape(after['original']['verdict'])
    final = first['final']
    metrics = [('仿真结构记录', f"{final['prefix_rows']} 行 · {final['newly_dead_edges']} 条断边"),
               ('原判据', old), ('新版旁路', '确认恰好三行' if actual['candidate'] else '未确认三行'),
               ('PSM1 / PSM3 最小抓持深度', f"{deep['psm1']:.3f} / {deep['psm3']:.3f} mm")]
    cards = ''.join(f'<div><small>{label}</small><strong>{value}</strong></div>' for label, value in metrics)
    row = actual['rows'][2]
    pre = figure(folder/'002_review.npz', before['frame_sha256'], '01　首刀前 · 尚未切开',
                 '第 2 帧，剪刀闭合。下方为第 1 至 5 行的旁路判读。', before['wall'])
    opened = first['views']['open']
    work = figure(folder/'005_work.npz', record['captures']['005_work']['sha256'],
                  '02　前进后 · 剪刀张开', f"第 5 帧，保护余量 {opened['room_mm']:.3f} mm，"
                  f"刀刃方向误差 {opened['blade_deg']:.3f}°。", work=True)
    post = figure(folder/'006_review.npz', after['frame_sha256'], '03　实际仿真首刀 · 剪刀已返回入口',
                  f"第 6 帧，第三行侧壁 {row.get('wall_px', 0)} 像素，深背景 {row.get('deep_px', 0)} 像素。",
                  actual, primary=True)
    prior = figure(native_root/preset['name']/'native_review.npz', preset['image_sha256'],
                   '对照　上轮预设三行缺口 · 剪刀停放', '来自另一实例，使用相同的双钳准备条件。', preset)
    return (f'<div class="metrics">{cards}</div><div class="views">{pre}{work}{post}{prior}</div>'
            f"<p>共监测 {support['steps']} 步。抓持深度取每步最深接触点的最小值。"
            '切后画面展示剪刀沿原路返回入口时的首次复核。</p>')


def page(root, native_root, summary, out):
    doc, batch = base.load(summary), base.load(root/'registration.json')
    check(doc['registration_sha256'] == base.sha256(root/'registration.json')
          and doc['id'] == batch['stage'] == 'phase3_shadow_cut_v1'
          and not doc['controller_authorized'] and [r['name'] for r in doc['cases']] == batch['schedule']
          and all(doc[k] == v for k, v in audit.totals(doc['cases']).items()), 'invalid shadow archive')
    previous = base.load(optics.verify(run.rehearsal.NATIVE, batch['preview']['native_sha256']))
    check(previous['registration_sha256'] == base.sha256(native_root/'registration.json'),
          'wrong preset archive')
    presets = {c['source']: c for c in previous['cases'] if c['mask'] == 63}
    options, sections = [], []
    for i, case in enumerate(doc['cases']):
        name = case['name']
        check(batch['placements'][name]['source'] == name, 'different preparation')
        label = f"{batch['cases'][name]['layer_m']*1000:.3f} mm" if name in batch['cases'] else '预演停止'
        options.append(f'<option value="{i}">第 {i+1} 组 · {label} · {escape(name)}</option>')
        body = panel(root, native_root, case, presets[name])
        sections.append(f'<section{" hidden" if i else ""}>{body}</section>')
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 3 · 实际首刀与预设缺口对照</title><style>{CSS}</style></head><body>
<header><small>PHASE 3　/　COPPELIASIM　/　首刀复核</small>
<h1>剪刀返回入口后，相机能否确认切通三行？</h1>
<p>旁路验证 {doc['shadow_verified']} / {doc['scheduled']}　·　原判据验收 {doc['original_verified']} / {doc['scheduled']}
　·　误接受 {doc['false_accepts']} 次</p>
<em>新版只记录判断。原判据负责停机，本批次最多执行一刀。</em></header>
<nav><label>准备条件 <select id="setup">{''.join(options)}</select></label>
<button id="detail" aria-pressed="true">局部放大</button><button id="whole" aria-pressed="false">完整画面</button></nav>
{''.join(sections)}
<footer><small>原生 ECM 的 RGB 图像，显示区域可切换。图中深度与接触数值来自非解剖仿真试片。
第三幅是本轮切后画面，第四幅是上轮独立对照。</small></footer>
<script>
const setup=document.querySelector('#setup'),detail=document.querySelector('#detail'),whole=document.querySelector('#whole');
setup.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==Number(setup.value));
function show(full){{
document.querySelectorAll('svg').forEach(v=>v.setAttribute('viewBox',full?v.dataset.full:v.dataset.crop));
detail.setAttribute('aria-pressed',!full);whole.setAttribute('aria-pressed',full);
}}
detail.onclick=()=>show(false);whole.onclick=()=>show(true);setup.onchange();
</script></body></html>"""
    with out.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(html+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('native_root', type=Path)
    parser.add_argument('--summary', type=Path, default=SUMMARY)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    page(args.root, args.native_root, args.summary, args.out)
