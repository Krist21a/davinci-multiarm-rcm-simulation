"""Compare simultaneous original pictures with two optical origins and post-seal mechanics."""
import json
import sys

from phase4_recovered_stage_audit import (ID,OUT,REPORT,capture,read,sha,check,lock,
                                         SLOTS,BRANCHES,TIMES,HD,WIDE,summarize)
from phase4_chain_gallery import image
import phase4_stationary_peaks_score as peaks

DEST = capture.DATA/(ID+'_review_viewer')/'index.html'
HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双钳回位后的视觉复核</title>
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

<main><header>Phase 4.7　/　无标记仿真　/　第三刀前闭剪</header>
<h1>双钳回位后，视觉还能识别牵拉变化吗？</h1>
<p>左图是静止对照。右图显示另一条从相同位置出发的轨迹。切换画面和位移参照，比较同一时刻的读数。单击图像可放大。</p>
<div class="bar"><nav id="guides"></nav><nav id="groups"></nav></div>
<div class="bar"><nav id="times"></nav><nav id="cameras"></nav></div>
<nav id="origin"></nav>
<div id="summary" aria-live="polite"></div>
<section><article id="direct"><h2>保持不动</h2><div class="caption" id="dtext"></div><div class="photo" id="dpic"></div><div id="dtable"></div></article>
<article id="reversed"><h2 id="name"></h2><div class="caption" id="rtext"></div><div class="photo" id="rpic"></div><div id="rtable"></div></article></section>
<small>正值表示内收或收窄，单位 mm。表中钳位及全宽变化随所选参照切换。状态核验固定采用第 353 步停靠时的双侧位移与全宽变化，并核对第 144 步至当前的三处材料跨度。广角纹理与轮廓各自正反匹配，要求左右两侧峰值都在原像素。该项只用于探索静止复查，运动中即使尚未越界也可能不通过。原有停机保持有效。所有仿真值仅供事后核对。</small>
<footer id="receipt">__NOTE__</footer></main>
<script>
const bundle=__DATA__,el=id=>document.getElementById(id);
const num=x=>x==null?'缺读':(x>0?'+':'')+x.toFixed(4);
const state=x=>x?'判为正常':'未确认正常';
let g=0,t=2,c=0,b=0,o=0;
function buttons(id,list,select){
 return list.map((label,i)=>{const b=document.createElement('button');b.textContent=label;
 b.onclick=()=>{select(i);show()};el(id).append(b);return b});
}
const guides=buttons('guides',bundle.map(x=>x.label),i=>g=i);
const names=['右钳外移','双钳内收','整体右移'];
const groups=buttons('groups',names,i=>b=i);
const times=buttons('times',['起点 · 515','中点 · 521','终点 · 527'],i=>t=i);
const cameras=buttons('cameras',['广角','高清'],i=>c=i);
const origin=buttons('origin',['相对第二刀停靠 · 353','相对回位确认 · 484'],i=>o=i);
function view(id,r){
 const img=el(id+'pic'); img.classList.remove('zoom');img.style.aspectRatio=c?'1152 / 1088':'4 / 3';
 img.innerHTML=r.pics[c];img.scrollTop=img.scrollLeft=0;img.onclick=()=>img.classList.toggle('zoom');
 const k=o?'restart':'park',q=r.refs[k],v=q.measured;
 el(id+'text').textContent='原高清判断　'+state(r.tests.previous)+'　｜　联合判断　'+state(r.tests[k]);
 const rows=[['左钳内收',num(v.sides[0]),num(q.arms[0])],['右钳内收',num(v.sides[1]),num(q.arms[1])],
 ['全宽收窄量',num(v.mm),num(q.mm)],['两种参照均通过',state(r.tests.both),r.reference?'正常':'越界'],
 ['广角原像素复查',r.center?'峰值居中':'未确认居中',r.reference?'正常':'越界']];
 el(id+'table').innerHTML='<table><thead><tr><th>观察量</th><th>视觉判断</th><th>仿真复核</th></tr></thead><tbody>'+
 rows.map((a,i)=>'<tr class="'+(i===3?'ref':'')+'">'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function show(){
 for(let [group,at] of [[guides,g],[times,t],[cameras,c],[groups,b],[origin,o]])group.forEach((btn,i)=>btn.setAttribute('aria-pressed',String(at===i)));
 const x=bundle[g],a=x.rows[0][t],r=x.rows[b+1][t];
 el('name').textContent=names[b];
 el('summary').textContent='第 '+r.tick+' 步　｜　'+names[b]+'　｜　联合视觉'+state(r.tests[o?'restart':'park'])+'，仿真复核'+(r.reference?'正常':'越界')+'。左钳用高清纹理，右钳用广角纹理。';
 view('d',a);view('r',r);
}
show();
</script></html>"""


def build(pin,peak_pin):
    folder = peaks.OUT
    test = read(folder/'summary.json')
    archive = read(folder/'scores.json')
    check(sha(folder/'summary.json')==peak_pin and test['scores']==sha(folder/'scores.json')
          and test==dict(peaks.result(archive),**peaks.inputs(),scores=test['scores']),'changed peak analysis')
    start = read(REPORT/'start.json')
    summary = read(REPORT/'summary.json')
    scores = read(REPORT/'scores.json')
    check(sha(REPORT/'summary.json')==pin and summary['paired'] and
          summary['scores']==sha(REPORT/'scores.json') and summary['lock']==sha(REPORT/'lock.json') and
          read(REPORT/'lock.json')==lock(REPORT) and summary==dict(summarize(scores,start['radii']),
          scores=summary['scores'],lock=summary['lock'],physical=start['physical']),'unverified scores')
    entries = []
    for n,label in zip(SLOTS,('1.5 mm 导轨','无导轨'),strict=True):
        cases = []
        for g in BRANCHES:
            root = OUT/g
            files = read(root/'lock.json')
            check(sha(root/'lock.json')==summary['physical'][g],'unverified source')
            seq = []
            for tag,aux,tick,x,z in zip(HD,WIDE,TIMES,scores[g][n]['rows'],archive[ID+'/'+g][n],strict=True):
                check(z['images'][1]==x['images'][1] and z['tick']==tick and z['reference']==x['reference'],
                      'different comparison frame')
                refs = {}
                for k in ('park','restart'):
                    q = x['actual'][k]
                    refs[k] = dict(measured=x['pairs'][k]['measurements']['jaw_texture'],
                                   arms=q['arms'],mm=q['relative']['full']['mm'])
                names = [n+'/'+s+'.npz' for s in (aux,tag)]
                seq.append(dict(tick=tick,center=z['observation']['center'],tests=x['tests'],refs=refs,reference=x['reference'],
                    pics=[image(root/key,files[key],label+' · '+g+' · '+str(tick)+' · '+lens)
                          for key,lens in zip(names,('广角','高清'),strict=True)]))
            cases.append(seq)
        entries.append(dict(label=label,rows=cases))
    page = HTML.replace('__NOTE__','原评分校验值　'+pin+'　／　静止复查校验值　'+peak_pin).replace('__DATA__',json.dumps(entries,allow_nan=False))
    DEST.parent.mkdir(exist_ok=False)
    DEST.write_text(page,encoding='utf-8')
    print('seal',sha(DEST),flush=True)


if __name__=='__main__':
    build(*sys.argv[1:])
