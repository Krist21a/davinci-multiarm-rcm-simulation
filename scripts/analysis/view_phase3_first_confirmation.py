"""Display lossless native camera frames from the paired single-bite controller check."""
import argparse
from html import escape
from pathlib import Path

import verify_phase3_first_confirmation as audit
from verify_phase3_first_confirmation import base, check, optics, run
from view_phase3_shadow_cut import CSS, figure

SUMMARY = run.ROOT/'validation/task/phase3_first_confirmation_v1/summary.json'


def panel(root, row):
    name = row['name']
    controls = []
    for arm in ('clear', 'tip'):
        case = row[arm]
        if 'error' in case:
            return '<p>复核未完成。'+escape(case['error'])+'</p>'
        folder = root/arm/name
        result = base.load(optics.verify(folder/'result.json', case['first']['result_sha256']))
        data = base.load(optics.verify(folder/'run.json', case['first']['run_sha256']))
        check(result['outcome'] == case['outcome'] and data['first_review'] == case['receipt']
              and data['captures']['006_review']['sha256'] == case['frame_sha256'], 'unbound stop')
        controls.append((folder, data))
    clear, tip = row['clear'], row['tip']
    fields = [('无遮挡 · 第三行', '切通' if clear['states'][2] == 'OPEN' else '未确认'),
              ('遮挡第三行面积', f"{row['visibility']['fraction']:.1%}"),
              ('无遮挡 / 遮挡断边数', ' / '.join(str(c['first']['final']['newly_dead_edges']) for c in (clear, tip))),
              ('配对复核', '通过' if row['passed'] else '未通过')]
    cards = ''.join(f'<div><small>{k}</small><strong>{v}</strong></div>' for k, v in fields)
    returns = []
    for (folder, _), case, label in zip(controls, (clear, tip), ('无遮挡', '尖端遮挡'), strict=True):
        decision = case['receipt']
        confirmed = decision['verdict'] == 'BELOW' and decision['prefix'] == 3
        title = label+(' · 确认三行后停机' if confirmed else ' · 未确认，保持停机')
        note = '本轮主判据 '+escape(decision['verdict'])+'　·　原判据 '+escape(case['reference'][0])
        returns.append(figure(folder/'006_review.npz', case['frame_sha256'], title, note, case, primary=confirmed))
    folder, data = controls[0]
    before = figure(folder/'002_review.npz', data['captures']['002_review']['sha256'],
                    '切前 · 入口复核', '第 2 帧，检查试片是否完整。')
    opened = clear['first']['views']['open']
    advance = figure(folder/'005_work.npz', data['captures']['005_work']['sha256'],
                     '首刀 · 张开到位', f"第 5 帧，保护余量 {opened['room_mm']:.3f} mm，"
                     f"刀刃方向误差 {opened['blade_deg']:.3f}°。", work=True)
    depth = clear['first']['support']['min_deepest_mm']
    return f"""<div class="metrics">{cards}</div><div class="views">{''.join(returns)}</div>
<p>无遮挡实例在 294 步中的最小抓持深度为 PSM1 {depth['psm1']:.3f} mm、PSM3 {depth['psm3']:.3f} mm。
抓持深度取每一步最深双面受压点的最小值。</p>
<details><summary>查看无遮挡实例的切前复核和张开进刀</summary>
<div class="views">{before}{advance}</div></details>"""


def page(root, summary, out):
    doc = base.load(summary)
    batch = base.load(optics.verify(root/'registration.json', doc['registration_sha256']))
    check(batch['stage'] == doc['id'] == 'phase3_first_confirmation_v1'
          and batch['confirmation'] == doc['protocol'] and not doc['further_motion_authorized']
          and [c['name'] for c in doc['cases']] == doc['protocol']['preparations']
          and all(doc[k] == v for k, v in audit.totals(doc['cases']).items()), 'unbound paired report')
    options, groups = [], []
    for i, row in enumerate(doc['cases']):
        name = row['name']
        thickness = batch['cases'][name]['layer_m']*1000
        options.append(f'<option value="{i}">第 {i+1} 组 · {thickness:.3f} mm · {escape(name)}</option>')
        groups.append(f'<section{" hidden" if i else ""}>{panel(root, row)}</section>')
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 3 · 首刀确认与遮挡停机</title><style>{CSS}
summary{{cursor:pointer;color:#11675e;font-weight:650;margin:16px 0}}
.views figure:nth-child(2){{border-top:2px solid #a66b27}}
</style></head><body>
<header><small>PHASE 3　/　COPPELIASIM　/　原生 ECM</small>
<h1>切口相同，控制器能否识别证据不足？</h1>
<p>每组使用两个独立的仿真实例。剪刀各闭合一次并返回入口。右侧实例只在最后一帧加入静止的钳口网格副本。</p>
<p>确认通过 {doc['verified_clear']} / 5　·　拒绝通过 {doc['verified_refusals']} / 5　·　配对通过 {doc['passed_pairs']} / 5</p>
</header><nav><label>试片和抓持条件 <select id="setup">{''.join(options)}</select></label>
<button id="crop" aria-pressed="true">局部放大</button><button id="whole" aria-pressed="false">完整画面</button></nav>
{''.join(groups)}
<footer><small>图中保留原生 RGB 像素。色块表示复核帧前五行的视觉判读。BELOW 表示只确认前三行，UNKNOWN 表示证据不足。
断边数来自事后结构核查。两个分支均禁止第二刀、撤回和释放试片。</small></footer>
<script>
const get=id=>document.getElementById(id), choice=get('setup');
choice.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==Number(choice.value));
function zoom(full){{
 document.querySelectorAll('svg').forEach(s=>s.setAttribute('viewBox',full?s.dataset.full:s.dataset.crop));
 get('crop').setAttribute('aria-pressed',!full);
 get('whole').setAttribute('aria-pressed',full);
}}
get('crop').onclick=()=>zoom(false);get('whole').onclick=()=>zoom(true);choice.onchange();
</script></body></html>"""
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(html+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--summary', type=Path, default=SUMMARY)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    page(args.root, args.summary, args.out)
