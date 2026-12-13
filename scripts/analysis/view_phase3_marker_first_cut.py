"""Build an offline viewer for the old open stop, new open frame and first review."""
import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image

import phase3_first_review as diagnosis
from verify_phase3_ecm_screen import base, camera, check, optics, run

ROOT = optics.ROOT
REVIEW = ROOT/'validation/task/phase3_first_review_v1/summary.json'
STYLE = """
*{box-sizing:border-box}body{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;
background:#f3f6f8;color:#132836;max-width:1250px;margin:auto;padding:32px 4vw 60px}
h1{font-size:clamp(26px,3.3vw,40px);line-height:1.3;margin:6px 0 10px}
h2{font-size:22px;margin:18px 0 10px}p{margin:6px 0 14px}small,b{color:#00645e}
header{padding-bottom:12px;border-bottom:1px solid #acbec7}label{padding:6px 14px 6px 2px;cursor:pointer}
input{accent-color:#00766b;margin:22px 6px 15px 0}
#h:checked~#nominal,#n:checked~#stress,#outline:not(:checked)~article circle{display:none}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}
figure,.notes{margin:0;overflow:hidden;border-radius:12px;background:white;border:1px solid #dbe3e9}
svg,img{display:block;width:100%}figcaption{padding:10px 16px}
.notes{padding:16px 24px}.notes strong{display:block;font-size:24px;line-height:1.5;margin:6px 0}
em{color:#9e3e06;font-style:normal}circle{stroke:#64ffdd;stroke-width:2;fill:none}
table{width:100%;text-align:right;border-collapse:collapse;font-size:15px}th,td{padding:5px;border-bottom:1px solid #e1e7ec}
th:first-child,td:first-child{text-align:left}summary{cursor:pointer;padding-top:12px}
footer{font-size:14px;margin-top:20px;color:#4a6370}
@media(max-width:780px){section{grid-template-columns:1fr}body{padding:16px}label{padding-right:6px}}
"""


def picture(folder, data, name, title, uv=None):
    with camera.file_for(folder, name, data['captures'][name]) as z:
        image = Image.fromarray(z['rgb'])
    buf = BytesIO()
    image.save(buf, format='PNG')
    source = b64encode(buf.getvalue()).decode('ascii')
    w, h = image.size
    box = '555 153 426 298' if uv is not None else '1050 832 330 244'
    ring = '' if uv is None else f'<circle cx="{uv[0]+.5}" cy="{uv[1]+.5}" r="17"/>'
    return f"""<figure><svg role="img" aria-label="{title}" viewBox="{box}" data-crop="{box}"
 data-full="0 0 {w} {h}"><image width="{w}" height="{h}" href="data:image/png;base64,{source}"/>{ring}
</svg><figcaption>{title}</figcaption></figure>"""


def page(before, after, dest):
    old = base.load(run.PRIOR)
    current = base.load(diagnosis.PRIOR)
    details = base.load(REVIEW)
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport"
 content="width=device-width,initial-scale=1"><title>Phase 3 · 第一刀的两项验证</title><style>{STYLE}</style>
<header><small>PHASE 3　/　双钳与有标记视觉　·　CoppeliaSim</small>
<h1>剪刀标记已可见，切口仍待光学确认</h1>
<p>两次仿真都准确切通了前三行。复核图像无法确认第三行已完全分离，控制器在第一刀后停止。</p></header>
<input type="radio" id="n" name="case" checked><label for="n">标准抓持</label>
<input type="radio" id="h" name="case"><label for="h">H 组抓持</label>
<input type="checkbox" id="outline" checked><label for="outline">标出近端标记</label>
<input type="checkbox" id="full"><label for="full">完整画面</label>"""
    for index, (a, b, c) in enumerate(zip(old['cases'], current['cases'], details['cases'], strict=True)):
        check(a['name'] == b['name'] == c['name'] and b['gates']['six_only']
              and b['gates']['native_replay'] and not b['gates']['primary'], 'wrong evidence')
        ref, folder = before/a['name'], after/b['name']
        x = base.load(optics.verify(ref/'run.json', a['run_sha256']))
        y = base.load(optics.verify(folder/'run.json', b['run_sha256']))
        check(c['frame_sha256'] == y['captures']['006_review']['sha256'], 'unbound review')
        corrected = y['captures']['005_work']['v3_marker']['proximal_uv']
        pixels = b['views']['open']['proximal_px']
        rows = c['rows'][:3]
        counts = ''.join(f"<tr><td>{r['row']+1}</td><td>{r['unexplained']}</td>"
                         f"<td>{r['categories']['rim']}</td><td>{r['deep']}</td></tr>" for r in rows)
        tag = 'nominal' if index == 0 else 'stress'
        text += f'<article id="{tag}"><h2>闭合前的工作相机</h2><section>'
        text += picture(ref, x, '005_work', '旧安装 · 黄色标记 0 像素', a['open_view']['predicted_uv'])
        text += picture(folder, y, '005_work', f'新安装 · 黄色标记 {pixels} 像素', corrected)
        text += """</section><p>青圈在旧图中表示预测位置，在新图中表示读到的黄色标记。两图均为剪刀张开后的第 5 帧。</p>
<h2>闭合后的独立复核</h2><section>"""
        text += picture(folder, y, '006_review', '第 6 帧 · ECM 主复核视角')
        text += f"""<div class="notes"><b>机械记录与原生重放一致</b><strong>切通 3 行，断开 6 条目标连接</strong>
<p>没有额外断边。双钳在 {b['support']['steps']} 个采样步中持续保持双面接触。</p>
<table><tr><th>试片行</th><th>未解释像素</th><th>其中侧壁色</th><th>深背景像素</th></tr>{counts}</table>
<p><em>光学判定为 UNKNOWN。</em> 前两行看得到部分深背景，第三行没有深背景像素。仅凭表面色标消失无法确认完全分离。</p></div></section>
</article>"""
    text += """<footer>原始相机 RGB 数据，仅调整显示区域。测试片为非解剖仿真材料，本次验证止于第一刀。</footer>
<script>document.querySelector('#full').addEventListener('change',event=>{
document.querySelectorAll('svg').forEach(v=>v.setAttribute('viewBox',event.target.checked?v.dataset.full:v.dataset.crop))
})</script></html>"""
    with dest.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(text+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    page(args.before, args.after, args.out)
