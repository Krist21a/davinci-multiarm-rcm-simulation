"""Offline inspection of sealed visual chain records. No simulator or renderer."""
from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

ARCHIVE = Path(__file__).resolve().parents[2]/'validation/task'
DATA = Path('F:/davinci_m5_learn')
VISITS = ('pair','second','third','fourth','fifth')
STEPS = ('切前','第一刀','第二刀','第三刀','第四刀')
WORK = ('arrival','park','second_park','third_park','fourth_park')
OPEN = (None,'advanced','second_arrival','third_arrival','fourth_arrival')
VIEWS = ('工作视角','闭刀前','广角','窄角')


def checked(path,pin):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError('changed record '+path.name)
    return data


def image(path,pin,alt):
    """Losslessly transport the original sensor pixels. The browser handles display size."""
    with np.load(BytesIO(checked(path,pin)),allow_pickle=False) as frame:
        rgb = frame['rgb']
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('not a sensor image')
    packet = BytesIO()
    Image.fromarray(rgb).save(packet,format='PNG')
    packet.seek(0)
    with Image.open(packet) as restored:
        if not np.array_equal(np.asarray(restored),rgb):
            raise ValueError('changed pixels')
    text = b64encode(packet.getvalue()).decode('ascii')
    h,w = rgb.shape[:2]
    return f'<img alt="{escape(alt)}" width="{w}" height="{h}" src="data:image/png;base64,{text}">'


def mm(n):
    return '—' if n is None else f'{n:.2f}'


def frame_set(root,files,name,log,n,visit):
    key = VISITS[n]
    tag = WORK[n]
    event = log[key]
    work = log[tag] if n else log['observations'][tag]
    if work['stamp']!=event['stamp']:
        raise ValueError('unmatched camera pose')
    fileset = [(VIEWS[0],tag+'.npz',work)]
    if n:
        fileset.append((VIEWS[1],OPEN[n]+'.npz',log[OPEN[n]]))
    for lens,label in zip(('wide','narrow'),VIEWS[2:],strict=True):
        shot = event['frames'][lens]
        expected = (f'{n:02d}_park_' if n else '01_arrival_')+lens+'.npz'
        if shot['file']!=expected or shot['shutter']['stamp']!=event['stamp']:
            raise ValueError('unbound exposure')
        fileset.append((label,'sweep/'+expected,shot['shutter']))
    ident = f'{name}-{n}'
    controls,frames,rules = [],[],[]
    for i,(label,file,exposure) in enumerate(fileset):
        rid = ident+'-'+str(i)
        key = name+'/'+file
        picture = image(root/key,files[key],label+' · '+STEPS[n])
        controls.append(f'<input type="radio" name="{ident}" id="{rid}"'+(' checked' if i==0 else '')+
                        f'><label for="{rid}">{label}</label>')
        frames.append(f'<figure>{picture}<figcaption>{label}　仿真时刻 {exposure["stamp"]:.2f} s</figcaption></figure>')
        rules.append(f'#{rid}:checked ~ div > figure:nth-child({i+1})'+'{display:block}')
    values = visit['measurements'] if n else [None]*4
    lo,hi = visit['interval'] or (None,None)
    metrics = [('工作视角两帧',f'{mm(values[1])} / {mm(values[0])}'),('广角',mm(values[2])),
               ('广角区间',f'{mm(lo)} – {mm(hi)}'),('窄角',mm(values[3]))]
    detail = ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k,v in metrics)
    approve = '通过' if visit['accepted'] else '已拦截'
    return (f'<style>{"".join(rules)}</style><section><h3>{STEPS[n]} <small>复核{approve}</small></h3>'
            f'<div class="lens">{"".join(controls)}<div>{"".join(frames)}</div></div>'
            f'<dl>{detail}</dl><footer>单位 mm　·　双视角处理 {visit["clocks"]["processing"]["ms"]:.0f} ms'
            f'　·　取景往返 {visit["elapsed_ms"]:.0f} ms</footer></section>')


def trajectory(root,files,registration,name,score):
    if not re.fullmatch(r'probe_[0-3]_0',name):
        raise ValueError('unexpected slot')
    key = name+'/run.json'
    log = json.loads(checked(root/key,files[key]))
    visits = score['visits']
    if log['slot']!=name or list(visits)!=list(VISITS[:len(visits)]) or score['closures']!=log['closures']:
        raise ValueError('changed history')
    band = registration['probes'][name]['band']
    title = '无导轨' if band is None else f'{1000*band:g} mm 导轨'
    final = score['damage']
    state = '独立核验完成' if score['verified'] else '未完成'
    prefix = ' → '.join(str(e['edges']['prefix_rows']) for e in final['events']) or '未闭刀'
    depth = ' / '.join(mm(score['support'][arm]['deepest_mm']) for arm in ('psm1','psm3'))
    end = '已撤回并松钳' if score['withdrawn'] and score['released'] else '未完成撤回与松钳'
    if score.get('error'):
        end += '　'+escape(score['error'])
    pictures = ''.join(frame_set(root,files,name,log,i,v) for i,v in enumerate(visits.values()))
    return (f'<details open><summary>{title}　{state} <small>采集编号 {log["seed"]}</small></summary>'
            f'<p>实际完整行数　{prefix}　·　断开 {final["lost"]} 条连接　·　偏切 {len(final["off_centre"])} 条<br>'
            f'双钳最深接触的全程最小值　{depth} mm　·　{end}</p><article>{pictures}</article></details>')


STYLE = """
*{box-sizing:border-box}body{background:#f1f5f6;color:#182e38;margin:0;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1500px;margin:auto;padding:28px 4vw}header{background:#103947;color:#fff;padding:30px 4vw}
header p{color:#cee7ea;margin:.5em 0}h1{line-height:1.35;font-size:clamp(23px,3vw,37px);margin:.4em 0}
strong{color:#90dcc6;font-weight:600;letter-spacing:.08em}summary{cursor:pointer;font-size:21px;font-weight:700}
small{font-size:14px;color:#087465;font-weight:550}summary small{margin-left:12px}
details{padding:16px 0 32px;border-top:1px solid #b4c8d0}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,354px),1fr));gap:20px}
section{background:white;padding:15px;border-radius:12px;border:1px solid #d8e3e6}
h3{margin:0 0 10px;font-size:19px}h3 small{float:right}label{display:inline-block;cursor:pointer;padding:5px 10px;border-radius:6px;color:#375963}
input{position:absolute;opacity:0;width:1px;height:1px}input:checked+label{background:#0d5d5e;color:white}
input:focus-visible+label{outline:3px solid #e29937}figure{display:none;margin:12px 0}
img{display:block;width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:#151e24;border-radius:7px}
figcaption,footer{color:#48616e;font-size:13px;margin-top:6px}dl{display:grid;grid-template-columns:auto 1fr;font-variant-numeric:tabular-nums}
dd{text-align:right;font-weight:600}footer{border-top:1px solid #e1e6e7;padding-top:9px}
"""


def render(study,pin):
    if not re.fullmatch(r'phase4_visual_chain_v[1-9][0-9]*',study):
        raise ValueError('expected visual chain archive')
    root,archive = DATA/study,ARCHIVE/study
    report = json.loads(checked(archive/'chain/summary.json',pin))
    scores = json.loads(checked(archive/'chain/scores.json',report['scores']))
    files = json.loads(checked(root/'lock.json',report['physical']))
    registration = json.loads(checked(root/'registration.json',files['registration.json']))
    if (list(scores)!=registration['closed_stage']['slots'] or registration['stage']!=study
            or report['verified']!=sum(r['verified'] for r in scores.values())):
        raise ValueError('incomplete gallery')
    entries = ''.join(trajectory(root,files,registration,n,v) for n,v in scores.items())
    times = report['processing']
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>无标记切割 · 原始相机记录</title><style>{STYLE}</style>
<header><strong>PHASE 4　 /　 {escape(study)}</strong><h1>无标记自主切割　{report['verified']} / {report['slots']} 条完成核验</h1>
<p>闭剪撤回 {report['withdrawals']} 条　·　双钳释放 {report['released']} 条　·　双视角处理 ≤ 200 ms　{times['timely_200_ms']} / {times['n']}</p></header>
<main><p>选择相机或闭刀前画面查看同一次切割。工作视角、广角和窄角来自同一停靠时刻，闭刀前画面来自进刀到位时刻。
仅展示实际采集的复核组。撤回和释放依据动作与结构记录核验。计时单列作对照。所有原始 RGB 画面均无叠加标注。</p>
{entries}<footer>非解剖 PBD 仿真试片　·　开发记录　·　报告 SHA-256　<wbr>{pin}</footer></main></html>"""


if __name__=='__main__':
    _,name,digest = sys.argv
    page = render(name,digest)
    output = DATA/(name+'_gallery.html')
    with output.open('x',encoding='utf8',newline='\n') as stream:
        stream.write(page)
    print(output,page.count('<img '),output.stat().st_size)
