"""Inspect all V16 native images. Switch the evaluator-only projection layer on or off."""
from base64 import b64decode
import json
import re

import numpy as np

import phase4_grip_sightlines as audit
from phase4_grip_sightlines import HOME,DATA,ID,PARENT,SLOTS,read,sha,check,sealed,locate
from phase4_chain_gallery import image

PIN = '1c79c33c2af93e27aa1b995e289d9544e213c327d386c216826a7df120216f9f'
LABEL = dict(open='张剪工作图',closed='闭剪工作图',field='调镜图',wide='复核广角',narrow='复核窄角')
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>双钳可见性 · 第十六版相机记录</title>
<style>
head,style,script,title,meta{display:none}body,header,main,h1,h2,p,footer{display:block}
body{min-width:0}header,footer,small{overflow-wrap:anywhere}select{white-space:nowrap;text-overflow:ellipsis}
section{grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr)}
*{box-sizing:border-box}body{font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif;margin:0;background:#edf2f4;color:#112f3b}
header{background:#112f3b;color:white;padding:22px max(4vw,calc((100vw - 1390px)/2))}
header b{color:#98dfd3;letter-spacing:.15em;font-size:13px}h1{font-size:clamp(22px,3vw,32px);line-height:1.3;margin:9px 0}
main{max-width:1450px;margin:auto;padding:18px 3vw}
nav,.bar{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
nav{margin-bottom:12px}label{font-weight:600}
button,select{border:1px solid #aec4ca;border-radius:6px;font:inherit;background:white;color:inherit;padding:5px 10px;max-width:100%}
button{cursor:pointer}button:hover{background:#d4ebe8}input{accent-color:#117466;width:16px;height:16px;vertical-align:-2px}
#compare{display:grid;grid-template-columns:1fr 1fr;gap:14px}article{padding:14px;background:white;border-radius:10px;min-width:0}
article select{width:100%;font-weight:600}section{height:clamp(260px,51vh,610px);margin:12px 0;display:grid;place-items:center;background:#11191e;border-radius:6px;overflow:hidden}
svg{height:100%;width:100%;display:block;min-height:0}svg circle{fill:none;stroke-width:2.3;vector-effect:non-scaling-stroke}
.hide svg g{display:none}section:fullscreen{height:100vh}small,footer{color:#455f6a}footer{margin-top:17px;overflow-wrap:anywhere}
h2{font-size:18px;margin:18px 0 4px}p{margin:6px 0}.green,.orange{font-weight:bold}.green{color:#117466}.orange{color:#92450a}
.bar{justify-content:space-between}strong{font-variant-numeric:tabular-nums}#align{background:#177168;color:white;padding:6px 13px;border-radius:6px}
@media(max-width:820px){#compare{grid-template-columns:1fr}section{height:42vh}nav{gap:9px}}
</style>
<header><b>PHASE 4.7　 /　 无标记仿真试片</b>
<h1>四条完整切割轨迹中的双钳可见性</h1>
四条轨迹共 212 张原图。右侧 848 个外侧取样位置均被前景遮挡，深度差中位数为 43.19 mm。</header>
<main>
<nav><label>轨迹 <select id="slot"></select></label><label>对比时刻 <select id="stage"></select></label>
<label><input id="overlay" type="checkbox" checked> 显示事后核验层</label>
<span class="green">青圈　左侧试片</span><span class="orange">橙圈　被挡住的右侧试片</span></nav>
<div id="compare"></div>
<div class="bar"><h2 id="align"></h2><button id="reset">恢复同一时刻的工作图与广角图</button></div>
<p>圆圈标出第 4 至 7 行、第 1 列和第 22 列的材料中心投影。位置来自独立评分，机器人收到的原图没有这些标注。左侧有可见线索，不能由此认定每个点都能跟踪。关闭核验层可查看原始 RGB。</p>
<p>每栏可独立选取该轨迹的 53 张原图。横移取相机光心相对工作位置在工作图平面上的位移长度。右侧深度差为四个位置各自 3×3 邻域的深度中位数与材料深度之差，正值表示前景更近。仿真步不同的两张图仅供分阶段查看。</p>
<footer>非解剖试片 · 开发集复核 · 无新增轨迹或控制动作<br>报告 SHA-256　__PIN__</footer>
</main>
<script>
const data=__RECORDS__;
const $=id=>document.getElementById(id);
const stages=[['切前','arrival','01_arrival'],['第一刀后','park','01_park'],['第二刀后','second_park','02_park'],['第三刀后','third_park','03_park'],['第四刀后','fourth_park','04_park']];
const panels=[0,1];
data.forEach((r,i)=>$('slot').add(new Option('轨迹 '+(i+1),i)));
stages.forEach((s,i)=>$('stage').add(new Option(s[0],i)));
$('stage').value='2';
function records(){return data[+$('slot').value]}
function show(i){
 const r=records()[+$('view'+i).value];
 const marks=r.xy.map((side,j)=>side.map(([x,y])=>'<circle stroke="'+(j?'#ffb048':'#4fffe4')+'" cx="'+x+'" cy="'+y+'" r="'+Math.max(r.w/150,4)+'"/>').join('')).join('');
 $('art'+i).innerHTML='<svg role="img" aria-label="相机原图与可选投影" viewBox="0 0 '+r.w+' '+r.h+'"><image width="'+r.w+'" height="'+r.h+'" href="'+r.src+'"/><g>'+marks+'</g></svg>';
 $('info'+i).textContent='光心横移 '+r.move.toFixed(2)+' mm　·　右侧前景近 '+r.gap.toFixed(2)+' mm';
 $('meta'+i).textContent='第 '+r.tick+' 步　·　'+r.w+' × '+r.h+'　·　'+r.name;
 const [a,b]=panels.map(j=>records()[+$('view'+j).value]);
 $('align').textContent=a.tick===b.tick?'同一仿真时刻 · 第 '+a.tick+' 步':'不同仿真时刻 · 第 '+a.tick+' 步与第 '+b.tick+' 步';
}
function reset(){
 const [,a,b]=stages[+$('stage').value];
 [a+'.npz','sweep/'+b+'_wide.npz'].forEach((name,i)=>$('view'+i).value=records().findIndex(r=>r.name===name));
 panels.forEach(show);
}
function populate(){
 panels.forEach(i=>{
   const select=$('view'+i);
   select.replaceChildren();
   records().forEach((r,j)=>select.add(new Option('第 '+r.tick+' 步　'+r.label+'　'+r.name.split('/').pop().slice(0,-4),j)));
 });
 reset();
}
panels.forEach(i=>{
 const panel=document.createElement('article');
 panel.innerHTML='<select aria-label="选择画面 '+(i+1)+'" id="view'+i+'"></select><section id="art'+i+'"></section><strong id="info'+i+'"></strong><div class="bar"><small id="meta'+i+'"></small><button>放大</button></div>';
 $('compare').appendChild(panel);
 $('view'+i).onchange=()=>show(i);
 panel.querySelector('button').onclick=()=>$('art'+i).requestFullscreen();
});
$('overlay').onchange=()=>document.body.classList.toggle('hide',!$('overlay').checked);
$('slot').onchange=populate;
$('stage').onchange=$('reset').onclick=reset;
populate();
</script></html>"""


def records(slot,scores,folder):
    manifest = read(HOME/PARENT/'lock.json')
    station = read(HOME/PARENT/'registration.json')['station']
    fixed = np.asarray(station['cam_R']),np.asarray(station['cam_t'])
    d = read(sealed(slot,'run.json'))
    with np.load(sealed(slot,'support.npz'),allow_pickle=False) as trace:
        nodes = trace['nodes']
    items = []
    for name,s in scores.items():
        tag = image(sealed(slot,name),manifest[slot+'/'+name],name)
        w,h,src = re.search('width="([0-9]+)" height="([0-9]+)" src="([^"]+)"',tag).groups()
        w,h = int(w),int(h)
        dest = folder/(slot+'_'+name.replace('/','_')[:-4]+'.png')
        with dest.open('xb') as stream:
            stream.write(b64decode(src.removeprefix('data:image/png;base64,'),validate=True))
        src = 'images/'+dest.name
        tick,stamp,R,t,f,kind = locate(d,name,[h,w],fixed)
        check(tick==s['tick'] and kind==s['kind'] and len(s['right'])==4 and all(s['right']),
              'different exposure')
        p = (nodes[tick-1,4:8][:,[1,22]]-t)@R
        xy = np.array([w,h])*.5-f*p[:,:,:2]/p[:,:,2:]
        check(np.all(xy>=0.) and np.all(xy<[w,h]),'out-of-view overlay')
        items.append(dict(name=name,tick=tick,label=LABEL[kind],w=w,h=h,src=src,
            xy=xy.transpose(1,0,2).round(3).tolist(),move=float(np.linalg.norm(s['centre_mm'][:2])),
            gap=float(np.median([v['gap_mm'] for v in s['right']]))))
    return sorted(items,key=lambda x:x['tick'])


def render(folder):
    p = HOME/ID
    s = read(p/'summary.json')
    rows = read(p/'scores.json')
    check(sha(p/'summary.json')==PIN and read(p/'start.json')==audit.plan()
          and s==dict(audit.summarize(rows),lock=sha(p/'lock.json'),scores=sha(p/'scores.json'))
          and s['overall']['foreground']==848 and s['overall']['images']==212,'unsupported report')
    folder.mkdir(parents=True,exist_ok=False)
    data = [records(slot,rows[slot],folder) for slot in SLOTS]
    contents = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    check('</' not in contents and all(len(r)==53 for r in data),'unsafe or missing record')
    return PAGE.replace('__PIN__',PIN).replace('__RECORDS__',contents)


if __name__=='__main__':
    path = DATA/(ID+'_viewer')/'index.html'
    html = render(path.parent/'images')
    with path.open('x',encoding='utf8',newline='\n') as stream:
        stream.write(html)
    print(path,path.stat().st_size,html.count('images/probe_'),sha(path))
