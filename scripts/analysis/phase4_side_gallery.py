"""Offline A/B comparison of unmodified wide images and removable metal contours."""
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
from phase4_parallax_screen import DATA,HOME,SLOTS,sha,read,check
from phase4_side_probe import KEYS,TICKS
import phase4_shaft_motion as vision

ID = 'phase4_side_probe_v1'
PIN = 'c37f04de0d2c881562c930728170399539f822ebdb8580c9c342ccace2c191e9'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>左右钳独立运动 · 广角图复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#193643;font:16px/1.6 "Microsoft YaHei UI",system-ui,sans-serif}
header{color:white;background:#142f3c;padding:20px max(3vw,calc(50vw - 690px))}header b{font-size:13px;color:#83e1d5;letter-spacing:.13em}
h1,h2,p{margin:5px 0}h1{font-size:clamp(22px,3vw,32px)}h2{font-size:18px}main{max-width:1460px;margin:auto;padding:20px 3vw}
nav,.legend,.buttons{display:flex;align-items:center;flex-wrap:wrap;gap:12px}[hidden]{display:none}nav{margin-bottom:12px}select,button{font:inherit;color:inherit;border-radius:5px;background:white;border:1px solid #acbcc2;padding:4px 9px;max-width:100%}
select{min-width:130px}button{cursor:pointer}button[aria-pressed=true]{background:#086b65;color:white;border-color:#086b65}input{accent-color:#086b65;width:17px;height:17px;vertical-align:-2px}
#panels{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:13px 0}article,details{min-width:0;background:white;border-radius:10px;padding:14px}
svg{display:block;width:100%;aspect-ratio:1.7;background:#121b20;border-radius:5px}g{pointer-events:none}.plain g{display:none}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:15px}td,th{padding:5px;border-bottom:1px solid #e2eaed;text-align:right;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}.full{width:100%;max-width:1120px;display:block;margin:auto}summary{cursor:pointer;font-weight:600}
#legend{margin:12px 0;font-weight:600}#status{font-weight:600}small,footer{color:#45616c;overflow-wrap:anywhere}footer{margin:15px 0;font-size:14px}
@media(max-width:820px){#panels{grid-template-columns:1fr}label{min-width:0}nav select{max-width:80vw}td,th{padding:3px}}
</style>
<header><b>PHASE 4.7　/　双钳运动核验</b>
<h1>从广角图辨别左右钳的移动</h1>
第二刀后保持相机和闭剪静止，先后让两只钳各回松 0.30 mm。右钳尖部位于遮挡后方。</header>
<main>
<nav><label>工况 <select id="slot"></select></label><label>图像对 <select id="pair"></select></label>
<label><input type="checkbox" id="overlay" checked> 显示两帧轮廓</label></nav>
<div class="buttons"><button id="first">前一张</button><button id="last">后一张</button><span id="status"></span></div>
<div id="legend" class="legend"><span style="color:#006964">青色　前一张轮廓</span><span style="color:#924807">橙色　后一张轮廓</span><small>两张图用相同的放大区域。点击按钮切换底图。</small></div>
<section id="panels"></section>
<details><summary>展开当前整幅原图</summary><img id="full" class="full" alt="当前未添加标记的全幅相机图"></details>
<p>单位为 mm，正值表示向试片内侧移动。轮廓与纹理两行是相机画面中的表观运动，工具中心位移由独立评分给出。方向相符不足以说明材料没有滑移。</p>
<footer>原图没有标注。轮廓层由广角图中的金属区域生成，关闭标注可对照原始像素。非解剖仿真试片，无动作授权。<br>报告 SHA-256　__HASH__</footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const state={quiet:'静止',inward:'内收',outward:'外移',unresolved:'未判定'};
const names=['初始静止','第一只钳移动','第二只钳移动','结束静止','双侧累计','双侧累计复拍'];
const fmt=v=>v===null?'—':v.toFixed(3);
let after=true;
data.forEach((row,i)=>$('slot').add(new Option(['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'][i],i)));
names.forEach((n,i)=>$('pair').add(new Option(n,i)));$('pair').value='1';
function update(){
 const row=data[+$('slot').value],p=row.pairs[+$('pair').value],a=row.views[p.i],b=row.views[p.j],v=after?b:a;
 $('first').setAttribute('aria-pressed',!after);$('last').setAttribute('aria-pressed',after);
 $('full').src=v.src;$('status').textContent='第 '+a.tick+' → '+b.tick+' 步　底图为第 '+v.tick+' 步';
 $('panels').className=$('overlay').checked?'':'plain';$('legend').hidden=!$('overlay').checked;
 $('panels').innerHTML=['left','right'].map((side,i)=>{
  const r=p.result[side],box=row.crops[i].join(' ');
  const outline=(v,c)=>'<path d="'+v.lines[i]+'" stroke="'+c+'" stroke-width="1.4" fill="none" vector-effect="non-scaling-stroke"/>';
  const tr=(label,mm,d)=>'<tr><td>'+label+'</td><td>'+fmt(mm)+'</td><td>'+state[d]+'</td></tr>';
  return '<article><h2>'+(i?'右侧器械杆与腕部':'左侧钳口与腕部')+'</h2><svg role="img" aria-label="放大的器械轮廓" viewBox="'+box+'"><image width="1280" height="960" href="'+v.src+'"/><g>'+outline(a,'#51fbec')+outline(b,'#ffb03d')+'</g></svg><table><thead><tr><th>读数</th><th>位移</th><th>方向</th></tr></thead><tbody>'+tr('金属轮廓',r.outline.mm,r.outline.state)+tr('内部纹理',r.texture.mm,r.texture.state)+tr('两者一致',null,r.agreement.state)+tr('实际工具中心',p.tcp_mm[i],p.labels[i])+'</tbody></table></article>'
 }).join('');
}
$('first').onclick=()=>{after=false;update()};$('last').onclick=()=>{after=true;update()};
$('slot').onchange=$('pair').onchange=$('overlay').onchange=update;update();
</script></html>"""

def contour(mask,crop):
    x,y,w,h = crop
    view = mask[y:y+h,x:x+w]
    runs = []
    for a in (0,1):
        rows,cols = np.nonzero(np.diff(view,axis=a))
        for i,j in zip(rows,cols,strict=True):
            runs.append(f'M{j+x+a} {i+y+1-a}'+('v1' if a else 'h1'))
    check(runs,'empty contour')
    return ''.join(runs)


def record(name,row,files):
    root = DATA/ID/name
    s = row['field']
    boxes = [v['box'] for v in s['shots'][0]['components']]
    # Fixed crops derived from the initial visible ends. Same pixel coordinates at every tick.
    crops = [[boxes[0][2]-170,boxes[0][3]-111,170,100],
             [boxes[1][0]+6,boxes[1][3]-115,170,100]]
    views = []
    for k,t,r in zip(KEYS,TICKS,s['shots'],strict=True):
        path = root/(k+'.npz')
        tag = image(path,files[name+'/'+path.name],k)
        url = re.search('width="1280" height="960" src="(data:image/png;base64,[a-zA-Z0-9+/=]+)"',tag)
        with np.load(path,allow_pickle=False) as frame:
            parts = vision.components(tuple(frame[k] for k in ('rgb','depth','valid')))
        check(r['tick']==t and url and all(p and p['box']==v['box'] for p,v in
              zip(parts,r['components'],strict=True)),'wrong optical frame')
        lines = [contour(p['mask'],crop) for p,crop in zip(parts,crops,strict=True)]
        views.append(dict(src=url[1],tick=t,lines=lines))
    pairs = [dict(i=p['i'],j=p['j'],tcp_mm=p['tcp_mm'],result=p['result'],
                  labels=[vision.direction(v) for v in p['tcp_mm']]) for p in s['pairs']]
    return dict(views=views,crops=crops,pairs=pairs)


def render():
    p = HOME/ID
    s = read(p/'field/summary.json')
    check(sha(p/'field/summary.json')==PIN and s['scores']==sha(p/'field/scores.json')
          and s['physical']==sha(p/'lock.json')==sha(DATA/ID/'lock.json')
          and s['observations']==20 and s['comparisons']==24 and not s['authority'],'wrong assessment')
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
