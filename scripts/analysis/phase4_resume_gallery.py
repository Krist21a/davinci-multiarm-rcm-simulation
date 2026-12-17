"""Compare unmodified native RGB frames across a measured view disturbance and continuation."""
from html import escape
import json
import math
import re
import sys

from phase4_chain_gallery import STYLE,ARCHIVE,DATA,trajectory,image,checked


def recovery(root,files,name,score):
    d = json.loads(checked(root/name/'run.json',files[name+'/run.json']))
    rec = score['recovery']
    title = '相机偏移' if rec['scenario']=='view_bias' else '原视角对照'
    items = []
    def picture(key,label,tick):
        tag = name+'/'+key+'.npz'
        if d[key]['sha256']!=files[tag]:
            raise ValueError('wrong image')
        img = image(root/tag,files[tag],label)
        items.append(f'<figure><b>{label}</b>{img}<figcaption>仿真步 {tick}</figcaption></figure>')
    for i,(key,item) in enumerate(zip(d.get('field',{}).get('frames',[]),rec['shots'],strict=True)):
        if d[key]['instant']['tick']!=item['tick'] or d[key]['digest']!=item['digest']:
            raise ValueError('wrong field clock or digest')
        label = '参考画面'
        if i:
            delta = math.hypot(*item['reading']['delta_px'])
            label = f'第 {i} 帧　偏移 {delta:.1f} px'
        picture(key,label,item['tick'])
    for key,item in zip(('resume_a','resume_b'),rec['work']):
        if d[key]['steps']!=item['tick'] or d[key]['digest']!=item['digest']:
            raise ValueError('wrong WORK clock or digest')
        picture(key,'进刀前重新观测',item['tick'])
    turns = sum(x['kind']=='optical' and x['accepted'] for x in rec['moves'])
    note = '两张新近景均确认五行切口' if rec['confirmed'] else '未通过恢复检查'
    if not items:
        return f'<p>{title}　·　未到达调镜环节</p>'
    return (f'<h3>{title}　·　主动调镜 {turns} 次　·　{note}</h3>'
            f'<div class="recovery">{"".join(items)}</div><h3>逐刀复核</h3>')


def entry(root,files,reg,name,score):
    page = trajectory(root,files,reg,name,score)
    return page.replace('<article>',recovery(root,files,name,score)+'<article>',1)


EXTRA = """
.recovery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,285px),1fr));gap:14px;margin-bottom:1.5em}
.recovery figure{display:block;margin:0;padding:12px;background:white;border-radius:10px}
.recovery img{margin-top:.5em;aspect-ratio:auto} img:hover{outline:2px solid #46b8a6}
"""


def render(study,pin):
    if not re.fullmatch(r'phase4_visual_resume_v[1-9][0-9]*',study):
        raise ValueError('expected visual chain archive')
    root,archive = DATA/study,ARCHIVE/study
    report = json.loads(checked(archive/'resume/summary.json',pin))
    scores = json.loads(checked(archive/'resume/scores.json',report['scores']))
    files = json.loads(checked(root/'lock.json',report['physical']))
    registration = json.loads(checked(root/'registration.json',files['registration.json']))
    if (list(scores)!=registration['closed_stage']['slots'] or registration['stage']!=study
            or report['verified']!=sum(r['verified'] for r in scores.values())):
        raise ValueError('incomplete gallery')
    entries = ''.join(entry(root,files,registration,n,v) for n,v in scores.items())
    times = report['processing']
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>无标记切割 · 原始相机记录</title><style>{STYLE}{EXTRA}</style>
<header><strong>PHASE 4　 /　 {escape(study)}</strong><h1>无标记自主切割　{report['verified']} / {report['slots']} 条完成核验</h1>
<p>偏移后完整切割 {report['active_recovery']} / 2 条　·　闭剪撤回 {report['withdrawals']} 条　·　双钳释放 {report['released']} 条　·　双视角处理 ≤ 200 ms　{times['timely_200_ms']} / {times['n']}</p></header>
<main><p>第二刀后，比较相机与参考画面的偏移。像素位移来自独立图像匹配。两条偏移试验各施加一次外部扰动，调镜次数只统计由图像触发的动作。<br>选择视角查看每次切割。工作视角、广角和窄角来自同一停靠时刻，闭刀前画面来自进刀到位时刻。
仅展示实际采集的复核组。撤回和释放依据动作与结构记录核验。计时单列作对照。所有原始 RGB 画面均无叠加标注。</p>
{entries}<footer>非解剖 PBD 仿真试片　·　开发记录　·　报告 SHA-256　<wbr>{pin}</footer></main></html>"""


if __name__=='__main__':
    _,name,digest = sys.argv
    page = render(name,digest)
    output = DATA/(name+'_gallery.html')
    with output.open('x',encoding='utf8',newline='\n') as stream:
        stream.write(page)
    print(output,page.count('<img '),output.stat().st_size)
