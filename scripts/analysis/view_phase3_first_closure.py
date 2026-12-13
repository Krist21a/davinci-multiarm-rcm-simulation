"""Build an offline comparison of the verified pilot's original camera frames."""
import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image

import verify_phase3_first_closure as pilot
from verify_phase3_first_closure import base, camera, check, optics

STYLE = """
*{box-sizing:border-box}body{background:#f3f5f6;color:#122832;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;
margin:auto;padding:3vh 4vw 8vh;max-width:1210px}h1{font-size:clamp(24px,4vw,40px);margin:.15em 0}
h2{margin:1.3em 0 .4em}p{margin:6px 0 14px}header{border-bottom:1px solid #b6c6cc;padding-bottom:15px}
small,strong{color:#006765}label{cursor:pointer;display:inline-block;margin:12px 18px 0 2px}
input{accent-color:#006765}section{display:grid;grid-template-columns:1fr 1fr;gap:15px}
figure{overflow:hidden;margin:0;background:white;border-radius:10px;border:1px solid #dce5e9}
svg,img{width:100%;display:block}figcaption{padding:12px 16px}
#marks:not(:checked)~main circle{display:none}#all:not(:checked)~main .all,#all:checked~main .detail{display:none}
summary{cursor:pointer;padding:10px 0}circle{fill:none;stroke:#23faeb;stroke-width:2}
@media(max-width:680px){section{grid-template-columns:1fr}body{padding:16px}}
"""


def uri(blob):
    return 'data:image/png;base64,'+b64encode(blob).decode('ascii')


def card(folder, d, frame, data, caption):
    with camera.file_for(folder, frame, d['captures'][frame]) as f:
        buf = BytesIO()
        Image.fromarray(f['rgb']).save(buf, format='PNG')
    x, y = data['predicted_uv']
    content = ''
    for cls, box in [('detail', '560 132 382 270'), ('all', '0 0 1280 960')]:
        content += f"""<svg class="{cls}" viewBox="{box}" role="img" aria-label="{caption}">
        <image width="1280" height="960" href="{uri(buf.getvalue())}"/>
        <circle cx="{x+.5}" cy="{y+.5}" r="17"/></svg>"""
    return f'<figure>{content}<figcaption><strong>{caption}</strong> · 第 {int(frame[:3])} 帧</figcaption></figure>'


def build(root, output):
    report = pilot.verify(root)
    saved = base.load(optics.ROOT/'validation/task/phase3_first_closure_v1/summary.json')
    check(report == saved, 'evidence differs from the two documented stops')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Phase 3 · 近端标记遮挡</title>
<style>{STYLE}</style><header><small>PHASE 3　/　CoppeliaSim　·　非解剖测试片</small>
<h1>剪刀张开后，近端标记消失</h1>
<p>青圈标出根据关节位置和相机标定推算的近端标记位置，仅用于离线复核。两次试验都在闭合前停下，试片没有新增断边。</p>
</header><input id="marks" type="checkbox" checked><label for="marks">显示预测位置</label>
<input id="all" type="checkbox"><label for="all">查看完整相机画面</label><main>"""
    for row in report['cases']:
        folder = root/row['name']
        d = base.load(optics.verify(folder/'run.json', row['run_sha256']))
        title = '标准抓持' if row['name'] == 'nominal' else 'H 组抓持'
        view, s = row['open_view'], row['support']
        html += f'<h2>{title}</h2><section>'
        html += card(folder, d, '004_work', row['closed_view'], '前进前 · 可识别')
        html += card(folder, d, '005_work', view, '前进后 · 标记不可见')
        html += f"""</section><p>近端标记投影范围内，{view['nearer_pixels']} / {view['projected_pixels']}
个像素测到了更近的表面，中位深度差 {view['median_gap_mm']:.2f} mm。试片色标仍可读。</p>
<details><summary>查看预拉后的双钳抓持和接触记录</summary>
<p>从预拉到停机共 {s['steps']} 个采样步。PSM1 和 PSM3 全程各自保留了
{s['retained']['psm1']} 和 {s['retained']['psm3']} 个原始双面接触点。每一步深达 2.5 mm 的点分别至少有
{s['min_deep_nodes']['psm1']} 和 {s['min_deep_nodes']['psm3']} 个。</p><section>"""
        for tag, file in [('正面', '01_loaded.png'), ('反面', '01_loaded_reverse.png')]:
            html += f'<figure><img alt="预拉{tag}" src="{uri((folder/file).read_bytes())}"><figcaption>{tag}</figcaption></figure>'
        html += '</section></details>'
    with output.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(html+'</main></html>\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.out)
