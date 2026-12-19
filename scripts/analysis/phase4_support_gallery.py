"""Local paired-shutter viewer. Keep the HD-only last frame visibly unpaired."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
from run_phase4_support_crossover_v1 import SLOTS,ID,OUT,HOME,check,sha,read,live
from phase4_sheet_projection_audit import ID as SHEET

PRIMARY = 'dbff7c8e314566d561efd43855a51c9840ef4a73a8c1bddac20ab3c71684a539'
SECONDARY = 'b57b1d19735dd4653b1bd7c029d68f9a07ed42db74a5f6ef85e561fdec058541'
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>同一时刻的两幅图 · 试片与器械回位</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f6;color:#183339;font:16px/1.55 "Microsoft YaHei UI",system-ui,sans-serif;margin:0}
main{max-width:1400px;margin:auto;padding:0 3vw}header{background:#113843;color:#fff;padding:19px max(3vw,calc(50vw - 655px))}
header b{color:#80ddd6;font-size:13px;letter-spacing:.1em}h1{font-size:clamp(20px,3vw,30px);margin:5px 0}h2{font-size:18px;margin:0 0 7px}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}select,button{font:inherit;background:white;border:1px solid #a6c3c4;border-radius:6px;color:inherit;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{background:#086660;color:white}input{accent-color:#086660}
#pictures,#analysis{display:grid;grid-template-columns:1fr 1fr;gap:14px}#analysis{margin:14px 0}
article,section{background:white;border-radius:10px;padding:14px;min-width:0}section{background:#dfeeea}#score{background:#f9e9d4;color:#654514}
#pictures img{display:block;width:100%;height:clamp(220px,36vh,480px);object-fit:contain;background:#152733;border-radius:5px;cursor:zoom-in}
#pictures.enlarged{grid-template-columns:1fr}#pictures.enlarged img{height:auto;cursor:zoom-out}
p{margin:3px 0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:5px;border-bottom:1px solid #c4dada;text-align:right}td:first-child,th:first-child{text-align:left}
small,footer{color:#50676e;font-size:14px}footer{overflow-wrap:anywhere;margin:12px 0}
@media(max-width:850px){#pictures,#analysis{grid-template-columns:1fr}td,th{font-size:14px;padding:4px}nav{gap:5px}}
</style>
<header><b>PHASE 4.7　/　无标记双钳回拉</b><h1>工具和试片是否同时回位？</h1>
第二刀后保持相机姿态和剪刀闭合。广角图判断运动侧，高清图判断试片支撑状态。</header>
<main>
<nav><select id="slot" aria-label="工况"></select>
<button id="b0">354 · 静止</button><button id="b1">366 · 内收</button><button id="b2">374 · 首次检查</button>
<button id="b3">382 · 末次检查</button><button id="b4">383 · 静止复拍</button>
<label><input id="reveal" type="checkbox" checked> 显示独立核验</label></nav>
<div id="pictures"></div>
<div id="analysis"><section id="readout"></section><section id="score"></section></div>
<small>点击图像放大。收窄量以第 144 步加载状态为参照，正值为收窄。原区间为第 1 至 14 列，完整外缘为第 1 至 22 列。几何复算不参与视觉控制。</small>
<footer>工具运动与试片形变分别判断。试片轮廓进度来自独立的事后图像比较。器械按预设轨迹运动，未执行程序建议。<br>评分记录　__HASH__</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id);
const stage={displaced:'内收',partial:'部分回拉',returned:'已回位',unresolved:'拒判'};
const label={would_pull:'建议牵拉',overstretch_veto:'过拉否决',in_band:'正常范围',dispersion:'离散过大',missing:'证据不足'};
const hint={consider_pull:'候选牵拉',hold:'保持',check_again:'请求复拍'};
const side={left:'左侧',right:'右侧'};
const pct=n=>Number.isFinite(n)?(100*n).toFixed(1)+'%':'—';
const mm=n=>Number.isFinite(n)?n.toFixed(3):'—';
const width=(k,m)=>'<tr><td>'+k+'</td><td>'+mm(m.e_out_mm)+'</td><td>'+label[m.action]+'</td></tr>';
const row=(name,m)=>'<tr><td>'+name+'</td><td>'+mm(m.mm)+'</td><td>'+label[m.action]+'</td></tr>';
const table=rows=>'<table><thead><tr><th>测量</th><th>收窄量 (mm)</th><th>判断</th></tr></thead><tbody>'+rows+'</tbody></table>';
let n=2;
['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'].forEach((v,i)=>$('slot').add(new Option(v,i)));
function update(){
 const p=data[+$('slot').value][n],r=p.hd,m=r.measures,s=r.proposal;
 for(let i=0;i<5;i++)$('b'+i).setAttribute('aria-pressed',i===n);
 $('pictures').innerHTML='<article><h2>广角 · 第 '+r.tick+' 步</h2>'+(p.wide||'本步只做高清复拍，没有新的广角输入。')+'</article><article><h2>高清 · 第 '+r.tick+' 步</h2>'+p.work+'</article>';
 const info=s?(side[p.seen]||'')+' · '+stage[s.state]+' · '+hint[s.suggestion]:(n===0?'静止参照':'仅核对材料状态');
 $('readout').innerHTML='<h2>现场视觉　'+info+'</h2>'+table(width('高清',m.hd)+width('横向复核',m.transverse)+width('合并判据',m.combined));
 $('score').hidden=!$('reveal').checked;
 const truth=p.actual?side[p.actual.side]+'回拉 '+pct(p.actual.fraction):(n===0?'静止参照':'静止复拍');
 const frac=p.sheet?'<p>试片轮廓进度　高清 '+pct(p.sheet.hd.fraction)+(p.sheet.wide?'　广角 '+pct(p.sheet.wide.fraction):'')+'</p>':'';
 $('score').innerHTML='<h2>独立核验　'+truth+'</h2>'+table(row('原区间',r.reference.original)+row('完整外缘',r.reference.outer))+frac;
}
for(let i=0;i<5;i++)$('b'+i).onclick=()=>{n=i;update()};
$('slot').onchange=$('reveal').onchange=update;
$('pictures').onclick=()=>$('pictures').classList.toggle('enlarged');
update();
</script></html>"""


def render():
    p,other = HOME/ID,HOME/SHEET
    report = read(p/'field/summary.json')
    s = read(other/'summary.json')
    check(sha(p/'field/summary.json')==PRIMARY==s['parent'] and sha(other/'summary.json')==SECONDARY
          and report['physical']==sha(p/'lock.json')==sha(OUT/'lock.json')==s['physical']
          and report['scores']==sha(p/'field/scores.json') and s['scores']==sha(other/'scores.json')
          and report['support_pair']['matched']==4,'unverified source')
    records,files = read(p/'field/scores.json'),read(p/'lock.json')
    sheets = read(other/'scores.json')
    check(list(records)==list(sheets)==list(SLOTS) and
          [read(p/'registration.json')['probes'][k]['band'] for k in SLOTS]==[.0005,.0001,.0015,None],
          'changed mounts')
    data = []
    for k in SLOTS:
        def img(tag):
            rel = k+'/'+tag+'.npz'
            return image(OUT/rel,files[rel],tag)
        f = records[k]['field']
        frames = []
        for i,r in enumerate(f['hd']):
            paired = 1<=i<=3
            decision = f['passive'][i-1]['assessments'][-1] if paired else None
            frames.append(dict(hd=r,work=img(live.HD_KEYS[i]),wide=img(live.KEYS[i+1]) if i<4 else None,
                               actual=f['actual'][i-1] if paired else None,
                               seen=decision['original']['side'] if paired else None,
                               sheet=sheets[k][i-2]['observations'] if i>=2 else None))
        data.append(frames)
    payload = json.dumps(data,allow_nan=False,separators=(',',':'))
    check('</script' not in payload.lower(),'unsafe content')
    return PAGE.replace('__HASH__',PRIMARY).replace('__DATA__',payload)


if __name__=='__main__':
    dest = OUT.parent/(ID+'_viewer')/'index.html'
    page = render()
    dest.parent.mkdir(exist_ok=False)
    with dest.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    print(dest,dest.stat().st_size,sha(dest))
