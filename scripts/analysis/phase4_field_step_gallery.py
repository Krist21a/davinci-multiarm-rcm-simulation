"""Inspect the full, unannotated WORK frames on each side of the actual ECM command."""
from html import escape
import json
import math
import sys

from phase4_chain_gallery import checked,image,ARCHIVE,DATA

NAMES = dict(occlusion_fixed='固定遮挡',occlusion_moving='移动遮挡',view_bias='相机偏移',nominal='静止对照')
LABELS = ('基准画面','调镜判断','下一张实拍')


def describe(row):
    case = row['field']
    if not case['complete']:
        return '停止于第 %d 刀后。%s'%(row['closures'],escape(str(row.get('error') or '记录不完整')))
    shots = case['shots'][1:]
    turns = [x for x in case['moves'] if x['kind']=='optical' and x['accepted']]
    motion = '未主动调镜'
    if turns:
        start,end = turns[0]['before'],turns[0]['after']
        motion = '相机实际转动 %.2f°'%math.dist(start[:2],end[:2])
    if case['scenario'].startswith('occlusion_'):
        values = []
        for s in shots:
            if not s.get('tip_px') or not s['reading']['foreground']:
                return motion+'，未取得可比较的刀尖和遮挡位置。'
            point = min(s['reading']['foreground'],key=lambda p:math.dist(p['center'],s['depth']['pixel']))
            values.append(s['tip_px'][1]-point['center'][1])
        return motion+'，遮挡中心与可见刀尖的垂直间隔从 %.1f 变为 %.1f 像素。'%tuple(values)
    values = [math.hypot(*s['reading']['delta_px']) for s in shots]
    return motion+'，画面相对基准的位移由 %.1f 变为 %.1f 像素。'%tuple(values)


def generate(name,pin):
    if name!='phase4_field_step_v2':
        raise ValueError('unexpected study')
    home,folder = ARCHIVE/name,DATA/name
    report = json.loads(checked(home/'field/summary.json',pin))
    raw = json.loads(checked(folder/'lock.json',report['physical']))
    scores = json.loads(checked(home/'field/scores.json',report['scores']))
    reg = json.loads(checked(folder/'registration.json',raw['registration.json']))
    if list(scores)!=reg['closed_stage']['slots'] or report['qualification'] or report['active_recovery']:
        raise ValueError('wrong study or claim')
    cards = []
    for slot,row in scores.items():
        d = json.loads(checked(folder/slot/'run.json',raw[slot+'/run.json']))
        field = row['field']
        title = NAMES[field['scenario']]
        band = reg['probes'][slot]['band']
        mount = '无导轨' if band is None else f'{1000*band:g} mm 导轨'
        status = '通过' if row['verified'] else '未通过'
        parts = []
        for i,(key,s) in enumerate(zip(d.get('field',{}).get('frames',[]),field['shots'],strict=True)):
            f = slot+'/'+key+'.npz'
            if d[key]['sha256']!=raw[f] or d[key]['instant']['tick']!=s['tick']:
                raise ValueError('unbound exposure')
            img = image(folder/f,raw[f],title+' '+LABELS[i])
            yaw,pitch,_ = d[key]['instant']['ecm']
            caption = f'{LABELS[i]}　·　仿真步 {s["tick"]}　·　{yaw:+.2f}° / {pitch:+.2f}°'
            parts.append(f'<figure><figcaption>{caption}</figcaption>{img}</figure>')
        if not parts:
            parts.append('<p>未到达第二刀后的观察位置，未采集对照画面。</p>')
        cards.append(f'<article><h2>{title}　·　{mount}　<small>{status}</small></h2>'
                     f'<p>{describe(row)}</p><div>{"".join(parts)}</div></article>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>第二刀后的单步调镜</title><style>
body{{margin:3vw auto;width:94%;color:#182e38;background:#f3f6f7;font:16px/1.65 system-ui,sans-serif}}
h1{{font-size:2rem}}h2{{font-size:1.25rem}}small{{font-size:.9rem}}article{{background:white;padding:1rem 1.6rem;margin:1rem 0;border-left:4px solid #29756f}}
div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:14px}}
figure{{margin:0}}figcaption{{font-size:14px;margin:.4rem 0}}img{{width:100%;height:auto}}footer{{word-break:break-all;color:#52717a}}
</style><header>PHASE 4　/　无标记仿真试片　/　第二刀后<h1>单步调镜前后对照</h1>
<p>四组中有 {report['verified']} 组通过，图像触发调镜 {report['actual_moves']} 次。预设相机偏移和最终回位单独记录。剪刀和双钳在取景期间保持静止。</p>
<p>原始画面没有叠加标记。遮挡物独立放在相机前方。角度依次为偏航和俯仰，位移由两张画面的中心区域匹配得到。
本次只检查一次动作的效果，不计为完整恢复或切割成功。</p></header>
{''.join(cards)}<footer>{name}　·　SHA-256　{pin}</footer></html>"""
    if html.count('<img ')!=report['observations']:
        raise ValueError('incomplete gallery')
    path = DATA/(name+'_gallery.html')
    with path.open('x',encoding='utf8',newline='\n') as file:
        file.write(html)
    return path


if __name__=='__main__':
    print(generate(*sys.argv[1:]))
