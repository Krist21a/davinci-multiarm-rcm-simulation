"""Lossless, co-timed crossed views with estimates and isolated post-seal checks."""
import json
from pathlib import Path
import sys

import phase4_return_memory_score as score
from phase4_return_memory_score import DATA,HOME,OUT,ROOT,live,run,study,read,sha,check,SLOTS,PAIRED
from phase4_chain_gallery import image
from phase4_return_isolated import ID,ROOT as REPLICA

DEST = DATA/(study.ID+'_viewer')/'index.html'
HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>两条回拉路径的同步视觉复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#1b3042;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1300px;padding:26px 3% 42px;margin:auto}header{color:#166566;font-weight:600}
h1{font-size:clamp(21px,3vw,33px);margin:6px 0}p{margin:5px 0 12px;color:#476174}
h2{font-size:19px;margin:0;color:#136596}#reversed h2{color:#a44314}
nav,.bar,section{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.bar{justify-content:space-between;margin:10px 0}
section{align-items:stretch;gap:16px}article{flex:1;min-width:min(410px,100%);background:white;border:1px solid #d3dddf;border-radius:12px;padding:14px}
button{padding:6px 14px;border:1px solid #b8ccce;border-radius:7px;background:white;color:#21414f;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#155963;border-color:#155963;color:white}#times button[aria-pressed=true]{background:#263f5b}
#summary{background:#ddedec;border-left:4px solid #155963;padding:10px 14px;margin:12px 0 14px}
.photo{aspect-ratio:4/3;background:#253543;overflow:auto;cursor:zoom-in}
.photo img{display:block;width:100%;height:auto}.photo.zoom img{width:auto;max-width:none}.photo.zoom{cursor:zoom-out}
table{font-variant-numeric:tabular-nums;font-size:14px;border-collapse:collapse;width:100%}
td,th{padding:5px;border-bottom:1px solid #e0e8ea;text-align:right}td:first-child,th:first-child{text-align:left}
th{font-weight:400;color:#516676}.ref{background:#eef4f6}small,footer{display:block;color:#516676;margin-top:12px;overflow-wrap:anywhere}
.caption{padding:6px 0 8px;font-size:14px}
</style>
<main><header>Phase 4.7　/　双钳支撑　/　无标记仿真图像</header>
<h1>同一钳位，两条路径</h1>
<p>左钳固定，右钳沿两条路径到达同一目标。切换导轨、步数与镜头，比较同一时刻的器械位置和试片变化。单击原图可放大。</p>
<nav id="guides"></nav>
<div class="bar"><nav id="times"></nav><nav id="cameras"></nav></div>
<div id="summary" aria-live="polite"></div>
<section><article id="direct"><h2>直接内收</h2><div class="caption" id="dtext"></div><div class="photo" id="dpic"></div><div id="dtable"></div></article>
<article id="reversed"><h2>先外移再回拉</h2><div class="caption" id="rtext"></div><div class="photo" id="rpic"></div><div id="rtable"></div></article></section>
<small>向内为正。位移和整片收窄量均相对第二刀停靠时刻，单位 mm。仿真材料点仅用于事后复算。右切缘相对钳位的读数是光学截线与钳位之差，不能单独用来判定滑移。原判据和新判据均无执行权限。</small>
<footer id="receipt">__NOTE__</footer></main>
<script>
const bundle=__DATA__,el=id=>document.getElementById(id);
const num=x=>x==null?'缺读':(x>0?'+':'')+x.toFixed(4);
const words={quiet:'带内',inward:'收窄',outward:'拉宽',unresolved:'未决',dispersion:'离散'};
const past={none:'未见反向',outward:'先外移再返回',inward:'先内收再返回',both:'双向往返',unresolved:'缺读'};
let g=1,t=3,c=0;
function buttons(id,list,select){
 return list.map((label,i)=>{const b=document.createElement('button');b.textContent=label;
 b.onclick=()=>{select(i);show()};el(id).append(b);return b});
}
const guides=buttons('guides',bundle.map(x=>x.label),i=>g=i);
const times=buttons('times',['动作前 · 354','第一次 · 366','第二次 · 374','终点 · 382'],i=>t=i);
const cameras=buttons('cameras',['广角','高清'],i=>c=i);
function view(id,r){
 const img=el(id+'pic'); img.classList.remove('zoom');img.style.aspectRatio=c?'1152 / 1088':'4 / 3';
 img.innerHTML=r.pics[c];img.scrollTop=img.scrollLeft=0;img.onclick=()=>img.classList.toggle('zoom');
 el(id+'text').textContent='右钳视觉历史　'+past[r.flags[1]]+'　｜　整片复算　'+words[r.target];
 const table=[['右钳净内收',num(r.sides[1]),num(r.arms[1])],['整片收窄量',num(r.sides.includes(null)?null:r.sides[0]+r.sides[1]),num(r.mm)],
 ['右切缘相对钳位',num(r.edge.relative[1]),num(r.relative_lips[1])],
 ['原整片区间',words[r.labels.frozen],words[r.target]],['仅按轮廓位移之和',words[r.labels.outline],words[r.target]],
 ['加入外移历史',words[r.labels.outward],words[r.target]]];
 el(id+'table').innerHTML='<table><thead><tr><th>观察量</th><th>视觉估计</th><th>仿真复核</th></tr></thead><tbody>'+
 table.map((a,i)=>'<tr class="'+(i===1?'ref':'')+'">'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function show(){
 for(let [group,at] of [[guides,g],[times,t],[cameras,c]])group.forEach((b,i)=>b.setAttribute('aria-pressed',String(at===i)));
 const x=bundle[g],a=x.direct[t],b=x.reversed[t];
 el('summary').textContent='第 '+a.tick+' 步　｜　右钳内收差 '+num(b.arms[1]-a.arms[1])+' mm　｜　整片收窄差 '+num(b.mm-a.mm)+' mm（先外移组减直接组）';
 view('d',a);view('r',b);
}
show();
</script></html>"""


def build(pin):
    p = HOME/study.ID
    summary = read(p/'summary.json')
    check(sha(p/'summary.json')==pin==sha(OUT/'summary.json')
          and summary['scores']==sha(p/'scores.json') and summary['scorer']==sha(Path(score.__file__))
          and sha(p/'paired/lock.json')==summary['lock'],'changed memory score')
    results = read(p/'scores.json')
    expected = score.summarize(**results)
    check(all(summary[k]==v for k,v in expected.items()),'different crossed results')
    data = []
    cfg = read(run.SPEC)
    for i,n in enumerate(SLOTS):
        sample = {}
        for j,g in enumerate(PAIRED):
            p = HOME/ID/g
            check(sha(p/'field/summary.json')==summary['parents'][j] and
                  sha(p/'lock.json')==read(p/'field/summary.json')['physical']==sha(REPLICA/g/'lock.json'),
                  'changed image set')
            files = read(p/'lock.json')
            d = read(REPLICA/g/n/'run.json')
            check(sha(REPLICA/g/n/'run.json')==files[n+'/run.json'],'changed shutter')
            band = read(p/'registration.json')['probes'][n]['band']
            label = '无导轨' if band is None else f'{1000.*band:g} mm 导轨'
            check(sample.setdefault('label',label)==label,'different conditions')
            role = cfg['paired'][j][i]
            seq = sample[role] = []
            for r,h,w in zip(results['rows'][g][n],live.HD_KEYS[:4],live.KEYS[1:],strict=True):
                def photo(tag):
                    key = n+'/'+tag+'.npz'
                    return image(REPLICA/g/key,files[key],label+' · '+str(r['tick'])+' · '+tag)
                check([d[h]['digest'],d[w]['digest']]==r['images'][3:] and d[h]['steps']==r['tick']
                      and d[h]['stamp']==d[w]['instant']['stamp'],'unbound gallery')
                seq.append(dict(r,pics=[photo(w),photo(h)]))
        data.append(sample)
    note = (f"四组配对包含 {summary['starts']} 种机械初态，8 个终点中有 "
            f"{8-summary['unseen_endpoints']['n']} 个图像组合已在历史数据出现。"
            "每条只执行两刀，未测试新的自主续切或释放。核验摘要　"+pin)
    html = HTML.replace('__NOTE__',note).replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False))
    check(html.count('data:image/png;base64,')==64,'wrong gallery size')
    return html


if __name__=='__main__':
    doc = build(sys.argv[1])
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(doc)
    check(DEST.read_text(encoding='utf8')==doc,'changed viewer')
    print(DEST,sha(DEST))
