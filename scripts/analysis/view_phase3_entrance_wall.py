"""Display registered native entrance controls without annotations over the sensor image."""
import argparse
from html import escape
from pathlib import Path

from verify_phase3_entrance_wall import base, check, optics, run, totals
import verify_phase3_entrance_partial as partial
from view_phase3_native_wall import LABELS, STATES, STYLE, image_svg

SUMMARY = run.ROOT/'validation/task/phase3_entrance_wall_v1/summary.json'
PARTIAL = run.ROOT/'validation/task/phase3_entrance_partial_v1/summary.json'
VIEWS = dict(clear='无遮挡', across='钳口横跨', tip='尖端居中', shifted='尖端局部遮挡', away='移到试片外')
EXTRA = """
section{grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
nav{margin:12px 0}button,select{padding:7px 12px}
h2{font-size:17px}.heading,.details{padding:12px}.detail{font-size:14px;margin-top:6px}
#summary{margin:18px 0;padding:10px 14px;background:#fff;border-left:4px solid #155f63}
@media(max-width:990px){section{grid-template-columns:1fr}article{max-width:600px;width:100%;margin:auto}}
"""


def panel(root, case, key):
    title = LABELS[case['mask']]
    folder = root/case['name']
    if not case['acquired']:
        return f'<article><div class="heading"><h2>{title}</h2></div><p>{escape(case["error"])}</p></article>'
    capture = 'tip' if key == 'shifted' else key
    obs = case['views'][capture]
    image = image_svg(folder/capture/'native_review.npz', obs['sha256'], title+' · '+VIEWS[key])
    decision = '确认恰好三行' if obs['candidate'] else '未确认恰好三行'
    passed = case['passed'] if key == 'shifted' else obs['passed']
    color, status = ('ok', '符合预期') if passed else ('failed', '未通过')
    rows = ''.join(f'<span class="{s}">{i} {STATES[s]}</span>' for i, s in enumerate(obs['states'], 1))
    if capture in ('across', 'tip'):
        v = obs['visibility']
        line = 4 if case['mask'] == 127 else 3
        text = f'第 {line} 行遮挡 {v["fraction"]:.1%} · {v["covered_px"]} / {v["strip_px"]} 像素'
    elif key == 'away':
        text = '试片判读区域逐像素一致' if obs['unchanged'] else '试片判读区域变化'
    else:
        text = '移除副本后整帧恢复' if case['restored'] else '移除副本后画面有差异'
    return f"""<article><div class="heading"><h2>{title}</h2><b class="{color}">{status}</b></div>
{image}<div class="details"><b>{decision}</b><div class="rows">{rows}</div>
<div class="detail">{text}</div><small>原判据 {escape(obs['original'][0])}</small></div></article>"""


def page(root, summary, shifted, supplement, out):
    doc, batch = base.load(summary), base.load(root/'registration.json')
    cases = doc['cases']
    check(doc['id'] == batch['stage'] == 'phase3_entrance_wall_v1'
          and doc['registration_sha256'] == base.sha256(root/'registration.json') == optics.digest(run.registration())
          and doc['protocol'] == batch['entrance'] and not doc['controller_authorized']
          and [c['name'] for c in cases] == list(batch['slots'])
          and all(doc[k] == v for k, v in totals(cases).items()), 'mismatched report')
    more = base.load(supplement)
    paired = {row['name']: row for row in more['cases']}
    check(more['id'] == 'phase3_entrance_partial_v1' and more['parent_sha256'] == base.sha256(summary)
          and more['registration_sha256'] == base.sha256(shifted/'registration.json')
          == optics.digest(partial.run.registration()) and not more['controller_authorized']
          and list(paired) == list(batch['slots']) and len(paired) == len(more['cases'])
          and all(more[k] == v for k, v in partial.totals(more['cases']).items()), 'mismatched supplement')
    options, groups = [], []
    for i, source in enumerate(batch['expected']):
        group = [c for c in cases if c['source'] == source]
        check([c['mask'] for c in group] == batch['entrance']['masks']
              and all(batch['slots'][c['name']] == dict(source=source, mask=c['mask']) for c in group),
              'mismatched group')
        for c in group:
            optics.verify(root/c['name']/'result.json', c['result_sha256'])
            extra = paired[c['name']]
            check((extra['mask'], extra['source']) == (c['mask'], c['source']), 'wrong pair')
            optics.verify(shifted/c['name']/'result.json', extra['result_sha256'])
        layer = batch['cases'][group[0]['name']]['layer_m']*1000
        options.append(f'<option value="{i}">第 {i+1} 组 · {layer:.3f} mm · {escape(source)}</option>')
        groups.append(group)
    buttons = ''.join(f'<button data-view="{key}">{label}</button>' for key, label in VIEWS.items())
    header = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 3 · 入口遮挡对照</title><style>{STYLE}{EXTRA}</style></head><body>
<header><small>PHASE 3　/　COPPELIASIM　/　原生 ECM</small>
<h1>剪刀停在入口时，切口还能看清吗？</h1>
<p>三列来自独立实例，分别预设 5、6、7 条连接断开。切换遮挡时，原剪刀、双钳和相机在各自实例中保持静止。</p>
<div id="summary">无遮挡误确认 {doc['false_accepts']} / {doc['negatives']}
　·　居中遮挡通过 {doc['blocked_passes']} / {2*doc['scheduled']}　·　局部遮挡通过 {more['verified']} / {more['scheduled']}
　·　移开对照通过 {doc['away']} / {doc['scheduled']}</div></header>
<nav><label>准备条件 <select id="choice">{''.join(options)}</select></label>
<button id="zoom" aria-pressed="true">切口局部</button><button id="all" aria-pressed="false">完整画面</button></nav>
<nav aria-label="遮挡方式">{buttons}</nav>
<p><small>标题标出预设缺口，图下依次给出前五行的离线判读。关键区域被挡时，三种缺口都应拒绝确认。</small></p>
<section id="cards"></section>
<footer>画面保留原始 RGB 像素，局部视图只改变显示范围。遮挡物是没有碰撞响应的等尺寸单片钳口副本。
局部遮挡来自独立配对批次，尖端向左平移 70 像素。移到试片外时可切换完整画面查看。所有判读仅用于复核，没有触发剪刀动作。</footer>
<noscript>请启用 JavaScript 查看对照。</noscript>"""
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(header)
        for i, group in enumerate(groups):
            for key in VIEWS:
                stream.write(f'<template id="set-{i}-{key}">')
                for case in group:
                    if key == 'shifted':
                        stream.write(panel(shifted, paired[case['name']], key))
                    else:
                        stream.write(panel(root, case, key))
                stream.write('</template>\n')
        stream.write("""<script>
const get=id=>document.getElementById(id), select=get('choice'), cards=get('cards');
let current='clear', full=false;
function zoom(whole){
 full=whole;
 cards.querySelectorAll('svg').forEach(svg=>svg.setAttribute('viewBox',full?'0 0 2560 1920':'1085 845 270 228'));
 get('zoom').setAttribute('aria-pressed',!full);
 get('all').setAttribute('aria-pressed',full);
}
const views=document.querySelectorAll('[data-view]');
function display(){
 cards.replaceChildren(get('set-'+select.value+'-'+current).content.cloneNode(true));
 views.forEach(btn=>btn.setAttribute('aria-pressed',btn.dataset.view===current));
 zoom(full);
}
views.forEach(btn=>btn.onclick=()=>{current=btn.dataset.view;display()});
select.onchange=display;
get('zoom').onclick=()=>zoom(false);
get('all').onclick=()=>zoom(true);
display();
</script></body></html>""")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('shifted', type=Path)
    p.add_argument('--summary', type=Path, default=SUMMARY)
    p.add_argument('--supplement', type=Path, default=PARTIAL)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    page(args.root, args.summary, args.shifted, args.supplement, args.out)
