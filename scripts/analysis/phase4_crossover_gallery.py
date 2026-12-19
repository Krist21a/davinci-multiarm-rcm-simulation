"""Read-only crossover viewer. The independent score can be hidden while reviewing shutters."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
from phase4_parallax_screen import DATA,HOME,SLOTS,sha,read,check
import phase4_side_gallery as base
from phase4_side_crossover import KEYS,TICKS

ID = 'phase4_side_crossover_v1'
PIN = 'da014f11fac57002764c0a9ac95305c19df4c91296981ad3c0946c33eaa5536e'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>左右交换回拉 · 现场判断与实际回位</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f3;color:#1a3639;margin:0;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1300px;padding:0 3vw;margin:auto}header{padding:23px max(3vw,calc(50vw - 610px));background:#12343b;color:white}
header b{font:600 13px/1.4 system-ui;color:#96e8cf;letter-spacing:.14em}
h1{font-size:clamp(21px,3vw,31px);margin:5px 0}h2{font-size:18px;margin:0 0 6px}
p{margin:6px 0}nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:15px 0}
select,button{font:inherit;background:white;color:inherit;border:1px solid #b6c9ca;padding:6px 9px;border-radius:6px}
button{cursor:pointer}button[aria-pressed=true]{background:#12635c;color:white}input{accent-color:#12635c}
section,article,details{background:white;border-radius:10px;padding:16px;min-width:0}section{overflow:auto}
#score{background:#e2efe9;padding:13px 16px;margin-top:12px;border-radius:9px}#pics{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
svg{width:100%;display:block;background:#0a1521;border-radius:5px}#full{display:block;width:100%;max-width:1120px;margin:auto}summary{cursor:pointer}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #dee7e6}th:first-child,td:first-child{text-align:left}
small,footer{color:#506568;font-size:14px}footer{margin:16px 0;overflow-wrap:anywhere}
@media(max-width:760px){#pics{grid-template-columns:1fr}section{padding:8px}th,td{padding:5px}nav{gap:6px}}
</style>
<header><b>PHASE 4.7　/　四组无标记仿真</b>
<h1>器械回拉到哪一步了？</h1>
四条轨迹按相同步数拍摄，只有两条最终回到原位。可隐藏独立核验，先看现场判断。</header>
<main>
<nav><select id="slot" aria-label="导轨工况"></select>
<button id="s0">第 366 步</button><button id="s1">第 374 步</button><button id="s2">第 382 步</button>
<label><input id="reveal" type="checkbox" checked> 显示独立核验</label></nav>
<section><h2 id="title"></h2><table><thead><tr><th>现场方法</th><th>运动侧</th><th>阶段</th><th>轮廓</th><th>纹理</th></tr></thead><tbody id="labels"></tbody></table>
<small>比例表示从内收位置朝原位回拉的进度。原方法分别对照两端，故每种特征有两个读数。第一张受扰图只确定内收侧。</small></section>
<div id="score"></div>
<nav><label>对照底图 <select id="frame" aria-label="对照底图"></select></label>
<label><input id="overlay" type="checkbox" checked> 叠加轮廓</label> <small>青色为原位，橙色为本次判断时的位置。</small></nav>
<div id="pics"></div>
<details><summary>展开当前底图的未标注全幅画面</summary><img id="full" alt="无标记广角原图"></details>
<footer>器械运动不能证明试片没有滑移。现场程序只做观察，双钳动作由实验安排。回拉比例和材料变化作为独立评分，不输入视觉程序。<br>核验摘要 SHA-256　__HASH__</footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const pct=v=>Number.isFinite(v)?(v*100).toFixed(1)+'%':'—';
const state={displaced:'已内收',partial:'部分回拉',returned:'已回位',unresolved:'拒判'};
const side={left:'左',right:'右'};
let stage=1;
['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'].forEach((v,i)=>$('slot').add(new Option(v,i)));
['当前判断图','原位图','内收图','首次静止图'].forEach((v,i)=>$('frame').add(new Option(v,i)));
function update(){
 const r=data[+$('slot').value],cur=r.views[stage+2],v=r.views[[stage+2,1,2,0][+$('frame').value]];
 const p=r.passive[stage].assessments.at(-1),s=p.original.side;
 for(let i=0;i<3;i++)$('s'+i).setAttribute('aria-pressed',stage===i);
 $('title').textContent='第 '+cur.tick+' 步的视觉判断';
 const tr=(name,label,x,y)=>'<tr><td>'+name+'</td><td>'+(side[s]||'—')+'</td><td>'+state[label]+'</td><td>'+x+'</td><td>'+y+'</td></tr>';
 const a=stage?p.original.progress:null;
 const fields=i=>a?a.slice(i,i+2).map(pct).join(' / '):'—';
 $('labels').innerHTML=tr('原方法',p.original.state,fields(0),fields(2))+
  ['distances','appearance'].map((k,i)=>tr(i?'图像投影':'距离比例',p.labels[k],pct(p.progress[k]?.[0]),pct(p.progress[k]?.[1]))).join('');
 const t=r.actual[stage],mm=r.material[stage+1].span.mm;
 $('score').hidden=!$('reveal').checked;
 $('score').textContent='工具中心实测　'+side[t.side]+'侧 · '+state[t.state]+'　回拉 '+pct(t.fraction)+'　相对第 354 步的试片外缘收窄量 '+mm.toFixed(3)+' mm';
 $('full').src=v.src;
 $('pics').innerHTML=[0,1].map(i=>{
  const path=(w,c)=>'<path d="'+w.lines[i]+'" stroke="'+c+'" stroke-width="1.4" vector-effect="non-scaling-stroke" fill="none"/>';
  const lines=$('overlay').checked?path(r.views[1],'#57ffd4')+path(cur,'#ffb13d'):'';
  return '<article><h2>'+(i?'右侧器械杆':'左侧钳口')+' · 底图为第 '+v.tick+' 步</h2><svg viewBox="'+r.crops[i].join(' ')+'" role="img"><image width="1280" height="960" href="'+v.src+'"/>'+lines+'</svg></article>';
 }).join('');
}
for(let i=0;i<3;i++)$('s'+i).onclick=()=>{stage=i;update()};
for(const k of ['slot','frame','overlay','reveal'])$(k).onchange=update;
update();
</script></html>"""


def record(name,row,files):
    with patch.multiple(base,ID=ID,TICKS=TICKS,KEYS=KEYS):
        data = base.record(name,row,files)
    data.pop('pairs')
    return dict(data,**{k:row['field'][k] for k in ('passive','actual','material')})


def render():
    p = HOME/ID
    s = read(p/'field/summary.json')
    check(sha(p/'field/summary.json')==PIN and s['scores']==sha(p/'field/scores.json')
          and s['physical']==sha(p/'lock.json')==sha(DATA/ID/'lock.json')
          and s['observations']==20 and s['comparisons']==28 and s['verified']==4 and not s['authority'],'wrong assessment')
    rows = read(p/'field/scores.json')
    files = read(p/'lock.json')
    batch = read(p/'registration.json')
    check(list(rows)==list(SLOTS) and [batch['probes'][k]['band'] for k in SLOTS]==
          [.0005,.0001,.0015,None],'changed mounts')
    data = [record(k,rows[k],files) for k in SLOTS]
    encoded = json.dumps(data,allow_nan=False,separators=(',',':'))
    check('</' not in encoded,'unsafe content')
    return PAGE.replace('__HASH__',PIN).replace('__DATA__',encoded)


if __name__=='__main__':
    dest = DATA/(ID+'_viewer')/'index.html'
    page = render()
    dest.parent.mkdir(exist_ok=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    print(dest,dest.stat().st_size,sha(dest))
