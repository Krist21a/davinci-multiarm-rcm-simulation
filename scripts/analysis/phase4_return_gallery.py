"""Offline A/B comparison of unmodified wide images and removable metal contours."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('task','tests','vision','learn')]
from unittest.mock import patch
from phase4_parallax_screen import DATA,HOME,SLOTS,sha,read,check
import phase4_side_gallery as base
from phase4_side_return import KEYS,TICKS

ID = 'phase4_side_return_v1'
PIN = 'b83e140e890fdd8e5af149d8d1d46ce2daad1d3d0ddd73e232bac716d86f9c69'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>单侧回拉 · 视觉与材料复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#193643;font:16px/1.6 "Microsoft YaHei UI",system-ui,sans-serif}
header{color:white;background:#142f3c;padding:20px max(3vw,calc(50vw - 690px))}header b{font-size:13px;color:#83e1d5;letter-spacing:.13em}
h1,h2,p{margin:5px 0}h1{font-size:clamp(22px,3vw,32px)}h2{font-size:18px}main{max-width:1460px;margin:auto;padding:20px 3vw}
nav,.legend,.buttons{display:flex;align-items:center;flex-wrap:wrap;gap:12px}[hidden]{display:none}nav{margin-bottom:12px}select,button{font:inherit;color:inherit;border-radius:5px;background:white;border:1px solid #acbcc2;padding:4px 9px;max-width:100%}
select{min-width:130px}button{cursor:pointer}button[aria-pressed=true]{background:#086b65;color:white;border-color:#086b65}input{accent-color:#086b65;width:17px;height:17px;vertical-align:-2px}
#panels{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:13px 0}article,details{min-width:0;background:white;border-radius:10px;padding:14px}
#evidence{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:16px}
#evidence h2{font-size:15px;font-weight:500}#evidence b{font-size:22px;font-weight:600;display:block;margin:3px 0}
#evidence article:first-child{background:#d9eee9;color:#14574e}#evidence article:last-child{background:#f6e9d7;color:#77490c}
svg{display:block;width:100%;aspect-ratio:1.7;background:#121b20;border-radius:5px}g{pointer-events:none}.plain g{display:none}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:15px}td,th{padding:5px;border-bottom:1px solid #e2eaed;text-align:right;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}.full{width:100%;max-width:1120px;display:block;margin:auto}summary{cursor:pointer;font-weight:600}
#legend{margin:12px 0;font-weight:600}#status{font-weight:600}small,footer{color:#45616c;overflow-wrap:anywhere}footer{margin:15px 0;font-size:14px}
@media(max-width:820px){#panels,#evidence{grid-template-columns:1fr}label{min-width:0}nav select{max-width:80vw}td,th{padding:3px}}
</style>
<header><b>PHASE 4.7　/　单侧回拉与试片响应</b>
<h1>器械回到原位时，试片恢复了多少？</h1>
第二刀后保持相机和闭剪静止，一只钳回松 0.30 mm，分两次各回拉 0.15 mm。另一只钳保持静止。</header>
<main>
<nav><label>工况 <select id="slot"></select></label><label>图像对 <select id="pair"></select></label>
<label><input type="checkbox" id="overlay" checked> 显示两帧轮廓</label></nav>
<div class="buttons"><button id="first">前一张</button><button id="last">后一张</button><span id="status"></span></div>
<div id="legend" class="legend"><span style="color:#006964">青色　前一张轮廓</span><span style="color:#924807">橙色　后一张轮廓</span><small>两张图用相同的放大区域。点击按钮切换底图。</small></div>
<section id="evidence" aria-live="polite"></section>
<section id="panels"></section>
<details><summary>展开当前整幅原图</summary><img id="full" class="full" alt="当前未添加标记的全幅相机图"></details>
<p>单位为 mm，正值表示向试片内侧移动。轮廓与纹理两行是相机画面中的表观运动，工具中心位移由独立评分给出。原位参考图取自第 354 步。外缘跨度取第 1 至 22 列，中央间距取第 11 至 12 列，两者都取第 4 至 7 行中位变化量。右钳尖部被遮挡，器械回位不能证明夹持区没有滑移。</p>
<footer>原图没有标注。轮廓层由广角图中的金属区域生成，关闭标注可对照原始像素。非解剖仿真试片，无动作授权。<br>报告 SHA-256　__HASH__</footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const state={quiet:'静止',inward:'内收',outward:'外移',unresolved:'未判定'};
const names=['静止复拍','回松 0.30 mm','第一次回拉','第二次回拉','初始 → 半程','初始 → 回拉结束','回松结束 → 回拉结束'];
const stages={unresolved:'未判定',displaced:'已内收',partial:'部分回拉',returned:'已回位'};
const fmt=v=>v===null?'—':v.toFixed(3);
let after=true;
data.forEach((row,i)=>$('slot').add(new Option(['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'][i],i)));
names.forEach((n,i)=>$('pair').add(new Option(n,i)));$('pair').value='3';
function update(){
 const row=data[+$('slot').value],p=row.pairs[+$('pair').value],a=row.views[p.i],b=row.views[p.j],v=after?b:a;
 $('first').setAttribute('aria-pressed',!after);$('last').setAttribute('aria-pressed',after);
 $('full').src=v.src;$('status').textContent='第 '+a.tick+' → '+b.tick+' 步　底图为第 '+v.tick+' 步';
 const sample=row.states.find(s=>s.tick===v.tick),m=row.material.find(s=>s.tick===v.tick);
 const d=sample?.assessments.at(-1),range=d?.progress;
 const label=d?(d.side?({left:'左侧',right:'右侧'}[d.side]+' · '):'')+stages[d.state]:'静止参照';
 const vs=range?'四个读数的回拉比例为 '+Math.round(100*Math.min(...range))+'% 至 '+Math.round(100*Math.max(...range))+'%':'尚无一致的相对位移读数';
 $('evidence').innerHTML='<article><h2>当前底图 · 当时的视觉判断</h2><b>'+label+'</b>'+vs+'</article><article><h2>独立复算 · 相对原位的收窄量</h2><b>'+(m?'外缘 '+fmt(m.span.mm)+' mm　中央 '+fmt(m.gap.mm)+' mm':'等待原位参照图')+'</b>正数表示间距缩小，负数表示扩大</article>';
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

def record(name,row,files):
    with patch.multiple(base,ID=ID,TICKS=TICKS,KEYS=KEYS):
        data = base.record(name,row,files)
    return dict(data,states=row['field']['passive'],material=row['field']['material'])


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
