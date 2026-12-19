"""Read-only contact timeline with original synchronized optical images, no rendered markers."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
import phase4_peak_return_audit as audit
from run_phase4_peak_return_v1 import SLOTS,ID,OUT,HOME,check,sha,read,live

PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>左钳外移与回位 · 深接触核验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f4;color:#19343b;font:15px/1.6 "Microsoft YaHei UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#102f38;color:#fff;padding:22px max(3vw,calc(50vw - 680px))}header small{letter-spacing:.09em;color:#98e1d9}
h1{font-size:clamp(22px,3vw,31px);margin:2px 0}h2{font-size:17px;margin:0 0 7px}p{margin:2px 0}
main{max-width:1420px;padding:0 3vw 20px;margin:auto}nav,.select{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin:15px 0}
button,select{border:1px solid #aec3c6;color:#163a42;font:inherit;background:white;border-radius:6px;padding:5px 9px;cursor:pointer}
button:hover{background:#e3efef}button[aria-pressed=true]{background:#006b64;color:white}button:disabled{opacity:.4;cursor:default}
input{flex:1;min-width:125px;accent-color:#00766e}output{font-weight:bold;min-width:85px}
.grid{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:12px}
article,section{background:white;padding:14px;border-radius:10px;min-width:0}article:first-child{border-top:3px solid #08766f}
article+article{border-top:3px solid #a9c2c4}svg{display:block;width:100%;height:auto;font:14px system-ui,sans-serif;fill:#456369}
#legend{font-size:14px;color:#346169}#legend b,.warn{color:#ac440f}#legend strong{color:#00766e}
table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:4px;border-bottom:1px solid #e0e8ea}td:first-child,th:first-child{text-align:left}
#pictures{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}#pictures.zoom{grid-template-columns:1fr}
img{display:block;background:#15222b;width:100%;height:clamp(210px,37vh,500px);object-fit:contain;border-radius:5px;cursor:zoom-in}
.zoom img{height:auto;cursor:zoom-out}small,footer{font-size:13px;color:#52696d}footer{margin-top:12px;overflow-wrap:anywhere}
#note{margin-top:12px;padding:9px 14px;background:#e0eeeb;border-radius:6px}#readout{margin-top:8px}
@media(max-width:840px){.grid,#pictures{grid-template-columns:1fr}main{padding:0 11px 16px}td,th{font-size:13px}button{font-size:14px}}
</style></head><body>
<header><small>PHASE 4.7　 /　 无标记仿真试片　 /　 第二刀后</small>
<h1>左钳外移时，两个深接触点能否保留？</h1>
<p>峰值 0.15 mm，随后回到起点。预设动作仅用于校准，视觉读数不发出指令。</p></header>
<main><nav><select id="slot" aria-label="工况"></select><span id="choices"></span></nav>
<div class="grid"><article><h2>左钳第二深接触点的抓入深度　·　mm</h2>
<div id="legend"></div><svg id="plot" viewBox="0 0 610 188" role="img" aria-label="抓入深度随仿真步变化"></svg>
<div class="select"><output id="tick" for="time"></output><input id="time" type="range" min="354" max="383" step="1" aria-label="仿真步"></div>
<small>虚线为 2.5 mm 要求。每步重新按深度排序，第二深的点可能发生变化。</small></article>
<article><h2>独立接触核验</h2><div id="proof"></div><div id="readout"></div></article></div>
<div id="note"></div><div id="pictures"></div>
<footer>原图可点击放大。光学图像不附加人工标记。接触编号、材料跨度与工具位置仅在视觉预测封存后用于核验。
四条轨迹共用三个不同的起点，不计作完整自主恢复。<br>本轮评分摘要　__PIN__<br>原轨迹评分摘要　__OLD__</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), fmt=x=>Number.isFinite(x)?x.toFixed(3):'—';
const choices=[[354,'起点'],[359,'上轮停机步'],[366,'外移峰值'],[374,'回位途中'],[382,'回位'],[383,'复拍']];
const names=['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'];
const state={in_band:'正常',would_pull:'需要牵拉',overstretch_veto:'过拉',missing:'缺读',dispersion:'离散过大'};
const btn=choices.map(([t,v])=>'<button id="b'+t+'">'+t+' · '+v+'</button>').join(' ');
$('choices').innerHTML=btn;
names.forEach((s,i)=>$('slot').add(new Option(s,i)));
let tick=366;
const x=t=>52+(t-354)*18.4, y=d=>154-(d-1.6)*96;
function plot(path,old){
 let lines='';
 [1.75,2,2.25,2.5,2.75,3].forEach(d=>{
 const c=d===2.5?'#a04e17':'#dce6e7';
 lines+='<path stroke="'+c+'" stroke-dasharray="'+(d===2.5?'6 4':'0')+'" d="M52 '+y(d)+' H586"/><text x="42" y="'+(y(d)+5)+'" text-anchor="end">'+d.toFixed(2)+'</text>';
 });
 for(const t of [354,359,366,374,383])lines+='<text x="'+x(t)+'" y="178" text-anchor="middle">'+t+'</text>';
 function curve(arr,color){
 let last=arr[arr.length-1];
 return '<polyline fill="none" stroke="'+color+'" stroke-width="2.8" points="'+arr.map(p=>x(p.tick)+','+y(p.left.second)).join(' ')+'"/><circle cx="'+x(last.tick)+'" cy="'+y(last.left.second)+'" r="4" fill="'+color+'"/>';
 }
 lines+=curve(path,'#00766e')+(old?curve(old,'#c05a27'):'');
 $('plot').innerHTML=lines+'<path stroke="#26454c" d="M'+x(tick)+' 9 V155"/><circle cx="'+x(tick)+'" cy="'+y(path[tick-354].left.second)+'" r="4" fill="#00766e" stroke="white"/>';
 $('legend').innerHTML='<strong>本轮减速外移</strong>　'+(old?'<b>上轮左钳外移，359 步停机</b>':'上轮该工况的动作不同，未叠加');
}
function update(){
 const d=data[+$('slot').value],last=d.path[d.path.length-1].tick;
 tick=Math.min(last,Math.max(354,tick));
 $('time').max=last;$('time').value=tick;$('tick').textContent='第 '+tick+' 步';
 choices.forEach(([t])=>{const b=$('b'+t);b.disabled=t>last;b.setAttribute('aria-pressed',tick===t)});
 const p=d.path[tick-354], o=d.old&&d.old[tick-354], frame=d.frames[tick];
 plot(d.path,d.old);
 const row=(name,g)=>'<tr><td>'+name+'</td><td>'+fmt(g.mm)+'</td><td>'+g.count+'</td><td class="'+(g.deep<2?'warn':'')+'">'+g.deep+'</td><td>'+fmt(g.second)+'</td><td>'+fmt(g.drift)+'</td></tr>';
 $('proof').innerHTML='<table><thead><tr><th>器械</th><th>外移</th><th>接触</th><th>深点</th><th>第二深</th><th>滑移</th></tr></thead><tbody>'+row('左钳',p.left)+row('右钳',p.right)+(o?row('上轮左钳',o.left):'')+'</tbody></table><small>长度单位 mm。接触和深点均为点数。滑移取初始接触点的中位数。</small>';
 $('readout').innerHTML='<p>左钳深点编号　'+(p.left.ids.join('、')||'无')+'</p><p>本轮截至该步失去的起始接触点　'+(p.lost.join('、')||'无')+'</p>'+(d.old?'<p class="warn">上轮第 359 步失去点 195，后续没有轨迹。</p>':'');
 $('note').textContent=frame?'切缘视觉估计收窄量 '+fmt(frame.mm)+' mm（'+state[frame.action]+'）。独立复算左侧 '+fmt(p.leftSpan)+' mm，右侧 '+fmt(p.rightSpan)+' mm。正值为收窄。':'该步没有曝光，只显示独立接触记录。请选择带画面的起点、峰值、回位途中、回位或复拍。';
 $('pictures').innerHTML=frame?'<section><h2>广角原图</h2>'+(frame.wide||'本步仅有高清复拍，无同步广角图。')+'</section><section><h2>高清原图</h2>'+frame.hd+'</section>':'';
}
choices.forEach(([t])=>$('b'+t).onclick=()=>{tick=t;update()});
$('time').oninput=()=>{tick=+$('time').value;update()};
$('slot').onchange=update;
$('pictures').onclick=e=>{if(e.target.tagName==='IMG')$('pictures').classList.toggle('zoom')};
update();
</script></body></html>"""


def timeline(f):
    path = f['deep_trace']
    original = set(path[0]['psm1']['depths'])
    missing = set()
    result = []
    for i,x in enumerate(path):
        check(x['tick']==354+i,'incomplete contact history')
        missing |= original-set(x['psm1']['depths'])
        def arm(k,index):
            v = x[k]
            return dict(count=len(v['depths']),deep=len(v['deep']),ids=[e['node'] for e in v['deep']],
                        mm=x['outward_mm'][index],second=v['second_mm'],drift=v['drift_mm'])
        result.append(dict(tick=x['tick'],left=arm('psm1',0),right=arm('psm3',1),
                      leftSpan=x['spans']['left']['mm'],rightSpan=x['spans']['right']['mm'],
                      lost=sorted(int(k) for k in missing)))
    return result


def render(pin):
    root = HOME/ID
    src = root/'field'
    s = read(src/'summary.json')
    rows = read(src/'scores.json')
    check(sha(src/'summary.json')==pin and sha(root/'lock.json')==sha(OUT/'lock.json')==s['physical']
          and s['scores']==sha(src/'scores.json') and s['lock']==sha(src/'lock.json')
          and s['evaluator']==sha(Path(audit.__file__)) and s['control']==audit.PIN
          and [read(root/'registration.json')['probes'][k]['band'] for k in SLOTS]==[.0005,.0001,.0015,None],
          'changed source or labels')
    files = read(root/'lock.json')
    previous = audit.earlier()[SLOTS[0]]['field']
    old = timeline(previous)
    check(old[-1]['tick']==359 and old[-1]['lost']==[195],'unverified support comparison')
    payload = []
    for k in SLOTS:
        def photo(tag):
            rel = k+'/'+tag+'.npz'
            return image(OUT/rel,files[rel],tag)
        f = rows[k]['field']
        path = timeline(f)
        frames = {}
        for i,b in enumerate(f['bank']):
            tick = b['tick']
            key = live.HD_KEYS[i]
            check(tick==live.HD_TICKS[i] and b['key']==key and
                  f['hd'][i]['tick']==tick and (i==4 or f['shots'][i+1]['tick']==tick),
                  'asynchronous image')
            m = b['methods'][live.fusion.WIDTH]
            frames[tick] = dict(mm=m['mm'],action=m['action'],hd=photo(key),
                                wide=photo(live.KEYS[i+1]) if i<4 else None)
        payload.append(dict(path=path,frames=frames,old=old if k==SLOTS[0] else None))
    text = json.dumps(payload,separators=(',',':'),allow_nan=False)
    check('</script' not in text.lower(),'unsafe payload')
    return PAGE.replace('__PIN__',pin).replace('__OLD__',audit.PIN).replace('__DATA__',text)


if __name__=='__main__':
    check(len(sys.argv)==2,'expected verified summary')
    page = render(sys.argv[1])
    dest = OUT.parent/(ID+'_viewer')/'index.html'
    dest.parent.mkdir(exist_ok=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    print(dest,dest.stat().st_size,sha(dest))
