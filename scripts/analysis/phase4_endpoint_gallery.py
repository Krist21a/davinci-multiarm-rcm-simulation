"""Local-only, post-lock overlays. No rendering in the simulator or the control path."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
import phase4_endpoint_reference as study
from phase4_endpoint_reference import DATA,P,BASE,HOME,eye,TICKS,live,SLOTS,exp,depth,sha,read,check

PIN = '9c8c2185926c5db4000724156449d3c824d47cd808a9ae104350791e13c3681c'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>材料点跟踪复核 · 无标记双钳回拉</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#163646;font:16px/1.55 system-ui,"Microsoft YaHei UI",sans-serif}
main{max-width:1240px;padding:0 3vw;margin:auto}header{background:#113241;color:white;padding:18px max(3vw,calc(50vw - 565px))}
header small{color:#90e5d2;font-weight:600}h1{margin:5px 0;font-size:clamp(20px,3vw,29px)}
nav,aside{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:14px 0}button,select{font:inherit;color:inherit;background:white;
border:1px solid #9fb6c0;border-radius:6px;padding:5px 10px;cursor:pointer}button[aria-pressed=true]{background:#076a6b;color:white}
article,section{background:white;border-radius:12px;padding:14px;min-width:0}article{background:#152936;color:white}
aside{justify-content:space-between;margin-top:0}aside label{cursor:pointer}input{accent-color:#00c596}
#area{display:grid;grid-template-columns:1.45fr 1fr;gap:14px}svg{width:100%;display:block;background:#101a23;border-radius:5px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right}td,th{padding:6px 3px;border-bottom:1px solid #e2e9ed}
td:first-child,th:first-child{text-align:left}h2{font-size:17px;margin:4px 0 8px}p{margin:10px 0}
footer{color:#4c6571;font-size:14px;margin:16px 0;overflow-wrap:anywhere}#note{background:#ffefcf;color:#724613;border-radius:6px;padding:10px}
@media(max-width:900px){#area{grid-template-columns:1fr}nav{gap:5px}td,th{font-size:14px}}
</style>
<header><small>PHASE 4.7　 /　第二刀后 · 事后核验</small><h1>视觉跟踪的点和材料点相距多远？</h1>
四条无标记轨迹，每条五次高清曝光。图层在评分后绘制，原始相机输入没有标记。</header>
<main><nav><select id="slot" aria-label="工况"></select>
<button id="b0">354 静止</button><button id="b1">366 内收</button><button id="b2">374 首次检查</button>
<button id="b3">382 末次检查</button><button id="b4">383 静止复拍</button></nav>
<div id="area"><article><aside>
<label style="color:#43ebef"><input type="checkbox" checked id="hd"> ○ 原高清</label>
<label style="color:#ffcf32"><input type="checkbox" checked id="edge"> □ 轮廓跟踪</label>
<label style="color:white"><input type="checkbox" checked id="true"> ＋ 几何投影</label></aside>
<div id="plot"></div><nav><button id="z0">两端</button><button id="z1">外侧局部</button>
<button id="z2">内侧局部</button><button id="z3">全图</button></nav>
<small>四行依次对应材料第 4 至 7 行。轮廓跟踪始于第 354 步，该步没有新匹配。关闭三个图层可单独查看原图。</small></article>
<section><h2>自加载以来的收窄量</h2><div id="decisions"></div><p id="note"></p>
<div id="errors"></div></section></div>
<footer>只复核第 1 至 14 列的支撑测量。正值表示收窄。几何投影可能落在遮挡物上，不能作为视觉测量输入。失配不等于发生了滑脱。<br>
核验摘要　__HASH__</footer></main>
<script>
const source=__DATA__, $=id=>document.getElementById(id);
const names=['0.5 mm 导轨 · 右侧','0.1 mm 导轨 · 左侧','1.5 mm 导轨 · 右侧','无导轨 · 左侧'];
const zooms=['585 115 420 280','602 138 136 105','828 267 136 105','0 0 1152 1088'];
const state={would_pull:'建议牵拉',in_band:'正常范围',missing:'缺读',dispersion:'分散',overstretch_veto:'过拉否决'};
let n=3,z=0;
names.forEach((s,i)=>$('slot').add(new Option(s,i)));
$('slot').value='1';
function icon(pair,k){
 if(!pair||!$(k).checked)return '';
 const x=pair[0]+.5,y=pair[1]+.5,r=z===3?5:z===0?2.4:1.65;
 let shape;
 if(k==='hd')shape='<circle r="'+r+'"/>';
 if(k==='edge')shape='<rect x="'+(-r)+'" y="'+(-r)+'" width="'+(2*r)+'" height="'+(2*r)+'"/>';
 if(k==='true')shape='<path d="M-'+r+' 0H'+r+' M0 -'+r+'V'+r+'"/>';
 const color={hd:'#43ebef',edge:'#ffcf32',true:'#fff'}[k];
 return '<g transform="translate('+x+' '+y+')" fill="none"><g stroke="#11212b" stroke-width="'+r*.79+'">'+shape+'</g><g stroke="'+color+'" stroke-width="'+r*.42+'">'+shape+'</g></g>';
}
function update(){
 const s=source[+$('slot').value][n],show=$('true').checked;
 for(let i=0;i<5;i++)$('b'+i).setAttribute('aria-pressed',i===n);
 for(let i=0;i<4;i++)$('z'+i).setAttribute('aria-pressed',i===z);
 const points=s.pts.map(p=>icon(p.hd,'hd')+icon(p.edge,'edge')+icon(p.actual,'true')).join('');
 $('plot').innerHTML='<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="第 '+s.tick+' 步端点复核" viewBox="'+zooms[z]+'"><image width="1152" height="1088" href="'+s.uri+'"/>'+points+'</svg>';
 const row=(k,v)=>v?'<tr><td>'+k+'</td><td>'+v.mm.toFixed(3)+' mm</td><td>'+state[v.action]+'</td></tr>':'';
 $('decisions').innerHTML='<table>'+row('原高清',s.hd)+row('轮廓跟踪',s.edge)+(show?row('几何复算',s.actual):'')+'</table>';
 $('note').textContent=!show?'几何核验已隐藏。':!s.edge?'静止参照保留此前累积的测量误差。':
 s.edge.action===s.actual.action?'本次轮廓判断与几何分类一致。':s.edge.action==='would_pull'?'误报。轮廓判断仍需牵拉，几何复算已在正常范围。':'漏报。几何复算仍需牵拉，轮廓读数处于正常范围。';
 $('errors').innerHTML=show?'<h2>原高清与材料投影距离 · 像素</h2><table><tr><th>行</th><th>外侧</th><th>内侧</th><th>外侧投影处</th></tr>'+
 [0,1,2,3].map(i=>'<tr><td>'+(i+4)+'</td><td>'+s.pts[2*i].error.toFixed(1)+'</td><td>'+s.pts[2*i+1].error.toFixed(1)+'</td><td>'+['其他','正面','金属'][s.pts[2*i].centre]+'</td></tr>').join('')+'</table>':'';
}
for(let i=0;i<5;i++)$('b'+i).onclick=()=>{n=i;update()};
for(let i=0;i<4;i++)$('z'+i).onclick=()=>{z=i;update()};
for(const name of ['slot','hd','true','edge'])$(name).onchange=update;
update();
</script></html>"""

def render():
    report = HOME/study.ID
    check(sha(report/'summary.json')==PIN and sha(BASE/'summary.json')==study.PIN and
          sha(report/'scores.json')==read(report/'summary.json')['scores'] and
          sha(BASE/'scores.json')==read(BASE/'summary.json')['scores'] and
          sha(P/'lock.json')==sha(exp.OUT/'lock.json')==read(P/'field/summary.json')['physical'],
          'missing checksums')
    geometry,motion = read(report/'scores.json'),read(BASE/'scores.json')
    files = read(P/'lock.json')
    check(sha(P/'registration.json')==files['registration.json'],'bad registration')
    cfg = read(P/'registration.json')
    check([cfg['probes'][k]['band'] for k in SLOTS]==[.0005,.0001,.0015,None],'unexpected mounts')
    rotation,origin = depth.prior.previous.work.sensor.validate_camera(cfg['station'])
    def project(p):
        return eye.local.rays(p.reshape(-1,3),eye.K)
    data = []
    for k in SLOTS:
        folder = exp.OUT/k
        check(all(sha(folder/n)==files[k+'/'+n] for n in ('run.json','support.npz')),'changed grid')
        with np.load(folder/'support.npz',allow_pickle=False) as raw:
            nodes = raw['nodes']
        d = read(folder/'run.json')
        entries = []
        for i,(tag,t) in enumerate(zip(live.HD_KEYS,TICKS,strict=True)):
            frame = geometry[k][i]
            check(frame['tick']==d[tag]['steps']==t,'incorrect shutter')
            actual = project((nodes[t-1,4:8][:,[1,14]]-origin)@rotation)
            hd = project(study.landmarks(d[tag]['event']['reply']['current']['baseline']))
            if i==0:
                home = hd
                direct,truth = (frame['prior'][name] for name in study.ANCHORS)
                edge = None
            else:
                pair = motion[k][i-1]
                check(pair['ticks']==[354,t] and all(v['used'] for v in pair['endpoints']),
                      'wrong anchor or missing match')
                direct,truth,edge = (pair['loaded'][name] for name in ('baseline','actual','native'))
                destination = home+np.array([v['measured_px'] for v in pair['endpoints']])
            pts = []
            for j,p in enumerate(frame['points']):
                check(abs(p['distance_px']-np.linalg.norm(hd[j]-actual[j]))<1.e-8,
                      'projection does not reproduce archived error')
                pts.append(dict(hd=hd[j].tolist(),edge=destination[j].tolist() if i else None,
                    actual=actual[j].tolist(),error=p['distance_px'],centre=p['centre']))
            path = tag+'.npz'
            img = image(folder/path,files[k+'/'+path],tag)
            entries.append(dict(tick=t,uri=img.split('src="')[1].split('"')[0],pts=pts,
                                hd=direct,actual=truth,edge=edge))
        data.append(entries)
    payload = json.dumps(data,separators=(',',':'),allow_nan=False)
    check('</script' not in payload.lower(),'unsafe payload')
    return PAGE.replace('__HASH__',PIN).replace('__DATA__',payload)


if __name__=='__main__':
    dest = DATA/(study.ID+'_viewer')/'index.html'
    page = render()
    dest.parent.mkdir(exist_ok=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    print(dest,dest.stat().st_size,sha(dest))
