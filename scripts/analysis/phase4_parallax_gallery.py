"""Inspect paired wide shutters and optional post-score overlays with no simulator connection."""
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
from phase4_parallax_screen import HOME,DATA,SLOTS,check,read,sha,eye,rig,possible

ID = 'phase4_parallax_paired_v1'
PIN = 'e40ee57fd504f9ae8f2cb4ab9d9969d21c54713ed9b571090723cd18e214f020'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>第二刀后 · 调镜往返复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#183242;font:16px/1.6 "Microsoft YaHei UI",system-ui,sans-serif}
header{background:#112f3b;color:#fff;padding:25px max(4vw,calc(50vw - 680px))}header b{color:#91ded8;letter-spacing:.1em;font-size:13px}
h1,h2,p{margin:6px 0}h1{font-size:clamp(23px,3vw,32px)}h2{font-size:18px}main{max-width:1460px;margin:auto;padding:20px 3vw}
nav,aside{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:15px}nav label{font-weight:600}select,button{font:inherit;border-radius:6px;background:white;border:1px solid #90a6b0;color:inherit;padding:5px 9px}
button{cursor:pointer}button:hover{background:#e8f9f8}input{accent-color:#10756e;width:17px;height:17px;vertical-align:-2px}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}article,figure{margin:0;border-radius:10px;background:white;padding:13px;min-width:0}
svg{width:100%;display:block;aspect-ratio:4/3;background:#141d24;border-radius:5px}svg:fullscreen{height:100vh;aspect-ratio:auto}
g{pointer-events:none}.hidden g{display:none}strong{font-size:18px;font-variant-numeric:tabular-nums;color:#086b61}
figure{margin-top:14px}table{font-size:15px;border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:7px;border-bottom:1px solid #dce6e8}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}
aside{margin-top:14px}small,footer{color:#496270;overflow-wrap:anywhere}footer{margin:18px 0;font-size:14px}
@media(max-width:840px){section{grid-template-columns:1fr}figure{overflow:auto}table{min-width:540px}}
</style>
<header><b>PHASE 4.7　 /　 无标记试片仿真</b>
<h1>第二刀后，移镜能多看见多少试片？</h1>
四组配对轨迹 · 双钳与闭合剪刀保持原位 · 每组一次移镜、一次回位</header>
<main>
<nav><label>试片 <select id="slot"></select></label>
<label><input type="checkbox" id="zoom" checked> 局部放大</label>
<label><input type="checkbox" id="marks" checked> 核验标注</label></nav>
<aside><b style="color:#006c6b">青线　光学遮挡边缘</b><b style="color:#945000">橙圈　右侧第 22 列</b>
<b style="color:#6c459d">紫点　右钳持续接触点</b></aside>
<section id="panels"></section>
<figure><h2 id="gain"></h2>
<p id="pose"></p>
<table><thead><tr><th>横线</th><th>移镜前</th><th>移镜预测</th><th>移镜实测</th><th>实测增益</th><th>回位复拍</th></tr></thead><tbody id="values"></tbody></table>
<small>单位为 mm。各列按光学坐标中的四条横线分别测量，实测增益为移镜后与移镜前的遮挡边缘横坐标之差。</small>
</figure>
<footer>三张图来自连续的仿真步。放大时以当前遮挡边缘为中心，切回全图可查看原始构图。点击各图下方按钮可全屏查看。橙圈和紫点来自封存后的独立评分，标示投影位置，画面中可能完全被挡住。控制器未收到这些信息。<br>
非解剖试片，配对开发实验。报告 SHA-256　__PIN__</footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), labels=['移镜前','移镜后','回位后'];
const fmt=x=>x.toFixed(3);
data.forEach((d,i)=>$('slot').add(new Option(['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'][i],i)));
function update(){
 const d=data[+$('slot').value], views=d.views, [a,b,c]=views.map(v=>v.edge), gain=b.map((x,i)=>x-a[i]);
 $('panels').className=$('marks').checked?'':'hidden';
 $('panels').innerHTML=views.map((v,i)=>{
  const box=$('zoom').checked?v.zoom.join(' '):'0 0 1280 960';
  const r=$('zoom').checked?1.7:5;
  const dots=(points,color,fill,size)=>points.map(([x,y])=>'<circle cx="'+x+'" cy="'+y+'" r="'+size+'" fill="'+fill+'" stroke="'+color+'" stroke-width="1.5" vector-effect="non-scaling-stroke"/>').join('');
  const overlay='<polyline fill="none" stroke="#53fffd" stroke-width="2" vector-effect="non-scaling-stroke" points="'+v.line.map(x=>x.join(',')).join(' ')+'"/>'+dots(v.line,'#052f32','#53fffd',r*.65)+dots(v.right,'#ffb239','none',r)+dots(v.contact,'#332046','#e5adff',r*.55);
  return '<article><h2>'+labels[i]+' · 第 '+v.tick+' 步</h2><svg role="img" aria-label="'+labels[i]+'的仿真原图" viewBox="'+box+'"><image width="1280" height="960" href="'+v.src+'"/><g>'+overlay+'</g></svg><p>最远有线索的材料列　<strong>'+v.col+'</strong></p><p>右侧抓持区　'+(v.visible?'可能可见':'未确认可见')+'</p><button>全屏查看</button></article>'
 }).join('');
 document.querySelectorAll('button').forEach(btn=>btn.onclick=()=>btn.parentElement.querySelector('svg').requestFullscreen());
 $('gain').textContent='四条横线的最小增益为 '+fmt(Math.min(...gain))+' mm';
 $('pose').textContent='相机偏航 '+fmt(d.q[0])+'°，俯仰 '+fmt(d.q[1])+'°。插入深度保持 80 mm。';
 $('values').innerHTML=a.map((x,i)=>'<tr><td>'+(3+i)+' mm</td>'+[x,d.forecast[i],b[i],gain[i],c[i]].map(z=>'<td>'+fmt(z)+'</td>').join('')+'</tr>').join('');
}
$('slot').onchange=$('zoom').onchange=$('marks').onchange=update;update();
</script></html>"""


def record(slot,row,files):
    root = DATA/ID/slot
    def source(name):
        path = root/name
        check(sha(path)==files[slot+'/'+name],'different evidence')
        return path
    d = read(source('run.json'))
    monitors = read(source('result.json'))['monitor']
    with np.load(source('support.npz'),allow_pickle=False) as trace:
        nodes = trace['nodes']
    loaded = d['observations']['arrival']['call']['result']
    origin,u,v = np.array([loaded[k] for k in ('front_m','u','v')])
    R0,t0 = eye.pose(eye.HOME,*rig())
    request = row['field']['decision']['result']
    views = []
    for i,shot in enumerate(row['field']['shots'][1:],1):
        key = 'field_'+str(i)
        tick = shot['tick']
        frame = d[key]
        check(shot['q']==request['route'][i-1]==frame['instant']['ecm']
              and tick==frame['instant']['tick']==353+i and len(shot['observed'])==4,
              'wrong exposure')
        matrix = np.array(frame['before']['matrix']).reshape(3,4)
        R,t = matrix[:,:3],matrix[:,3]
        def pixels(points):
            uv = eye.project((points-t)@R)+.5
            check(np.all(uv>=0) and np.all(uv<eye.SIZE),'outside image')
            return uv.round(3).tolist()
        p = origin+.001*(np.outer(shot['observed'],u)+np.outer(eye.LEVELS,v))
        edge = pixels(p@R0.T+t0)
        ids = monitors[tick-1]['health']['psm3']['retained']
        right = pixels(nodes[tick-1,4:8,22])
        contact = pixels(nodes[tick-1].reshape(-1,3)[ids])
        xy = np.mean(edge,axis=0)
        zoom = [*np.rint(xy-[120,90]).astype(int).tolist(),240,180]
        col = max([c for c,n in enumerate(shot['candidates'],14) if n>=3],default=0)
        tag = image(source(key+'.npz'),frame['sha256'],key)
        url = re.search('width="1280" height="960" src="(data:image/png;base64,[a-zA-Z0-9+/=]+)"',tag)
        check(url and len(contact)>=3 and col>=14,'missing image or support')
        views.append(dict(tick=tick,edge=shot['observed'],line=edge,right=right,contact=contact,
                          visible=possible(shot['psm3']),zoom=zoom,col=col,src=url[1]))
    return dict(views=views,q=request['route'][1],forecast=request['predicted'])


def render():
    p = HOME/ID
    s = read(p/'field/summary.json')
    check(sha(p/'field/summary.json')==PIN and s['scores']==sha(p/'field/scores.json')
          and s['physical']==sha(p/'lock.json')==sha(DATA/ID/'lock.json')
          and s['observations']==16 and not s['authority'],'different paired report')
    rows = read(p/'field/scores.json')
    files = read(p/'lock.json')
    batch = read(p/'registration.json')
    check(list(rows)==list(SLOTS) and [batch['probes'][k]['band'] for k in SLOTS]==
          [.0005,.0001,.0015,None],'changed mounts')
    data = [record(k,rows[k],files) for k in SLOTS]
    encoded = json.dumps(data,allow_nan=False,separators=(',',':'))
    check('</' not in encoded,'unsafe data')
    return PAGE.replace('__PIN__',PIN).replace('__DATA__',encoded)


if __name__=='__main__':
    dest = DATA/(ID+'_viewer')/'index.html'
    page = render()
    dest.parent.mkdir(exist_ok=False)
    with dest.open('x',encoding='utf8',newline='\n') as stream:
        stream.write(page)
    print(dest,dest.stat().st_size,sha(dest))
