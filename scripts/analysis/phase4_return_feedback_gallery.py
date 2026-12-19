"""Lossless local comparison of the two third-park feedback experiments after scoring."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_return_feedback_v2 as trial
from phase4_chain_gallery import image
from phase4_return_feedback_audit import (TIMES,base,HOME,read,sha,check,START,MIDPOINT,END,SLOTS)
from phase4_pull_cadence import lab,spans

import phase4_return_repeat as repeat

DEST = trial.DATA/(repeat.ID+'_viewer')/'index.html'
DIAGNOSTIC = '0c4cf9f84be406e1984b18c790103e80762ba9047657700ab2d22db14a7c56a3'
PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>第三刀之后 · 双钳回松对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff2f1;color:#173138;font:15px/1.55 "Microsoft YaHei UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{background:#102e33;color:white}main,.head{max-width:1440px;margin:auto;padding:20px 3vw}.head{padding-block:22px}
h1,p,h2{margin:0}h1{font-size:clamp(23px,3vw,33px);font-weight:600}h2{font-size:18px}
header small{letter-spacing:.12em;color:#a2e4cf}header p{color:#c9dbdb}
nav,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
nav{margin-bottom:14px}button{color:inherit;background:white;border:1px solid #bdd0cf;font:inherit;border-radius:6px;padding:6px 13px;cursor:pointer}
button:hover{border-color:#22765c}button[aria-pressed=true]{background:#00665b;color:white;border-color:#00665b}
#plots,#cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
section,article{background:white;padding:15px 18px;border-radius:10px}
section svg{width:100%;height:auto;display:block;font-size:13px;fill:#537073}
article{border-top:3px solid #596d94}article+article{border-color:#007d64}
article p{margin:6px 0}.legend{margin:5px 0}b{font-weight:600}.quiet,.good{color:#006e57}.bad{color:#a34321}
.ticks{margin:13px 0}input{min-width:170px;flex:1;accent-color:#007a65}output{font-weight:700}
.table{width:100%;border-collapse:collapse;text-align:right}.table td,.table th{padding:5px 4px;border-bottom:1px solid #e5eaea}.table :is(th,td):first-child{text-align:left}
.small,footer{font-size:13px;color:#51696c}footer{margin-top:18px;overflow-wrap:anywhere}
img{display:block;width:100%;height:clamp(210px,32vh,490px);object-fit:contain;background:#101f23;cursor:zoom-in;border-radius:6px;margin-top:8px}
#cards.zoom{grid-template-columns:1fr}#cards.zoom img{height:auto;cursor:zoom-out}
.no{background:#eef3f2;border-radius:6px;padding:18px;margin-top:10px}
@media(max-width:790px){#plots,#cards{grid-template-columns:1fr}.head,main{padding:14px}button{padding:5px 9px;font-size:14px}article,section{padding:12px}}
</style></head><body>
<header><div class="head"><small>PHASE 4.7　/　无标记仿真试片　/　配对开发试验</small>
<h1>第三刀后，哪一侧需要回松？</h1>
<p>两版使用相同的外移和拍摄时刻。第 469 步由视觉提出回松动作，之后用材料几何独立核验。</p></div></header>
<main><nav id="cases" aria-label="扰动工况"></nav>
<div class="row legend"><b style="color:#596d94">━ 第一版</b><b class="quiet">━ 第二版</b><span class="small">曲线重叠时以第二版颜色显示。绿色区域为三段跨度分别适用的原范围。</span></div>
<div id="plots"><section><h2>右侧跨度变化 · mm</h2><div id="right"></div></section>
<section><h2>整片跨度变化 · mm</h2><div id="full"></div></section></div>
<div class="row ticks"><output id="time" for="tick"></output><input id="tick" type="range" min="463" max="475" value="475" aria-label="仿真步">
<button data-t="463">停放</button><button data-t="469">判断</button><button data-t="475">终点</button></div>
<nav id="lens" aria-label="画面"><button data-l="hd">高清切口</button><button data-l="wide">广角双钳</button><span class="small">点击原图可放大。中间步骤不插值补图。</span></nav>
<div id="cards"></div>
<footer>外移方向以各钳远离中心为正。跨度取加载时宽度减当前宽度，负值表示张开。恢复要求末两步三段跨度均在原范围内。
终点复判仅用于评估，每条最多执行一次回程。配准误差筛查只作离线对照，不能证明组织或双钳已经稳定。画面未经标注。材料节点、接触和滑移仅用于封存后的独立核验。四条均为第三刀后锁定剪刀的开发试验，未授权第四刀、释放或资格评估。
<br>第一版核验摘要　__OLD__<br>第二版核验摘要　__NEW__<br>终点复判摘要　__REPEAT__</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), fmt=n=>Number.isFinite(n)?n.toFixed(3):'—';
const names=['静止对照','左钳外移','右钳外移','双钳外移'], colors=['#596d94','#007d64'], state={out:'外移',still:'静止',unknown:'未决'};
let slot=2,tick=475,lens='hd';
$('cases').innerHTML=names.map((x,i)=>'<button data-i="'+i+'">'+x+'</button>').join('');
function series(key){
 const x=t=>51+(t-463)*42,y=n=>12+(.16-n)*355, line=(a,b,c,d,s)=>'<path stroke="'+s+'" d="M'+a+' '+b+' L'+c+' '+d+'"/>';
 let svg='<rect x="51" y="'+y(.12)+'" width="504" height="'+(.24*355)+'" fill="#e3f4eb"/>';
 for(const v of [.12,0,-.12,-.22])svg+=line(51,y(v),555,y(v),'#b9d0cd')+'<text x="43" y="'+(y(v)+5)+'" text-anchor="end">'+v.toFixed(2)+'</text>';
 for(const t of [463,466,469,472,475])svg+='<text x="'+x(t)+'" y="183" text-anchor="middle">'+t+'</text>';
 svg+=line(x(tick),8,x(tick),159,'#9d552f');
 data[slot].forEach((run,i)=>{
   const pts=run.path.map(v=>x(v.t)+','+y(v.s[key].mm)).join(' ');
   const z=run.path[tick-463];
   svg+='<polyline fill="none" points="'+pts+'" stroke="'+colors[i]+'" stroke-width="2.8"/><circle fill="'+colors[i]+'" cx="'+x(tick)+'" cy="'+y(z.s[key].mm)+'" r="'+(i?4:6)+'"/>';
 });
 $(key).innerHTML='<svg role="img" aria-label="第一版与第二版的跨度变化" viewBox="0 0 582 194">'+svg+'</svg>';
}
function card(run,i){
 const v=run.path[tick-463], c=run.choice, title=i?'第二版 · 加密截线与切口佐证':'第一版 · 四条截线';
 const action=run.action==='veto'?'限位否决':run.action==='stay'?'保持不动':(c.return_sides.every(Boolean)?'双钳':c.return_sides[0]?'左钳':'右钳')+'回位';
 const table='<table class="table"><tr><th>当前步</th><th>左侧</th><th>右侧</th><th>整片</th></tr><tr><td>跨度变化 mm</td>'+['left','right','full'].map(k=>'<td class="'+(v.s[k].action==='in_band'?'good':'bad')+'">'+fmt(v.s[k].mm)+'</td>').join('')+'</tr>'+
 [['钳位变化 mm',v.mm.map(fmt)],['深接触点',v.deep],['滑移 mm',v.slip.map(fmt)]].map(([k,f])=>'<tr><td>'+k+'</td><td>'+f[0]+'</td><td>'+f[1]+'</td><td>—</td></tr>').join('')+'</table>';
 const img=run.frames[tick];
 const who=p=>p.every(Boolean)?'双钳':p[0]?'左钳':p[1]?'右钳':'无';
 const repeat=run.final.some(Boolean);
 const outcome='<p class="'+(repeat&&run.ok?'bad':'small')+'">终点复判建议回松　'+who(run.final)+'　·　离线配准复核后　'+who(run.filtered)+'</p>';
 return '<article><div class="row"><h2>'+title+'</h2><b class="'+(run.ok?'good':'bad')+'">'+(run.ok?'终点正常':'终点仍有异常')+'</b></div>'+
 '<p>第 469 步　'+c.sides.map((s,j)=>(j?'右':'左')+state[s]).join(' · ')+'　<strong>'+action+'</strong></p>'+
 '<p class="small">切口增宽证据'+(c.wider?'成立':'不足')+'　共同截线 '+run.levels+' 条　判断用时 '+Math.round(run.ms)+' ms</p>'+outcome+table+
 (img?img[lens]:'<div class="no">第 '+tick+' 步没有拍摄图像，可选择停放、判断或终点查看。</div>')+'</article>';
}
function show(){
 $('time').textContent='第 '+tick+' 步'; $('tick').value=tick;
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.i==slot||b.dataset.t==tick||b.dataset.l===lens)));
 series('right');series('full');$('cards').innerHTML=data[slot].map(card).join('');
}
document.addEventListener('click',e=>{
 const el=e.target;
 if(el.tagName==='IMG'){$('cards').classList.toggle('zoom');return}
 if(el.tagName!=='BUTTON')return;
 if(el.dataset.i!==undefined)slot=Number(el.dataset.i);
 if(el.dataset.t!==undefined)tick=Number(el.dataset.t);
 if(el.dataset.l!==undefined)lens=el.dataset.l;
 show();
});
$('tick').addEventListener('input',e=>{tick=Number(e.target.value);show()});show();
</script></body></html>
"""


def snapshot(exp,pin):
    root = exp.OUT
    q = root/'fixture'
    report = read(q/'summary.json')
    check(pin==sha(q/'summary.json')==sha(HOME/exp.ID/'fixture/summary.json')
          and report['scores']==sha(q/'scores.json')==sha(HOME/exp.ID/'fixture/scores.json')
          and report['physical']==sha(root/'lock.json')==sha(HOME/exp.ID/'lock.json')
          and report['lock']==sha(q/'lock.json') and base.lock(q)==read(q/'lock.json')
          and report['complete']==4 and not (report['full_cuts'] or report['release'] or report['qualification']),
          'unsealed comparison')
    files = read(root/'lock.json')
    scores = read(q/'scores.json')
    check(sha(repeat.OUT/'summary.json')==DIAGNOSTIC==sha(HOME/repeat.ID/'summary.json')
          and read(repeat.OUT/'summary.json')['scores']==sha(repeat.OUT/'scores.json'),'changed repeat evidence')
    requests = {q['n']:q for q in read(repeat.OUT/'scores.json') if q['g']==exp.ID and q['t']==END}
    predictions = read(q/'predictions.json')
    output = []
    for name,order in zip(SLOTS,base.ORDERS,strict=True):
        score = scores[name]
        check(score['order']==order and score['complete'] and score['pair']['matched'],'incomplete pair')
        d,r,a,_ = base.read_case(root,name)
        frames = {}
        for hd,wide,t,i in TIMES:
            check(d[hd]['steps']==d[wide]['steps']==t and d[hd]['stamp']==d[wide]['stamp']
                  and d[wide]['paired']==d[hd]['digest'],'different shutter')
            photos = frames[t] = {}
            for k,key in (('hd',hd),('wide',wide)):
                rel = name+'/'+key+'.npz'
                photos[k] = image(root/rel,files[rel],str(t)+' / '+key)
        path = []
        for t in range(START,END+1):
            xyz,tcp = a['nodes'][t-1],a['tcp'][t-1]
            m = r['monitor'][t-1]
            deep = lab.policy.supports(xyz,m['contacts'],a['u'],a['v'],.000575)
            mm = 1000.*((tcp[:,:,3]-a['tcp'][START-1,:,:,3])@a['u'])*[-1.,1.]
            item = dict(t=t,s=spans(a['nodes'][143],xyz),mm=mm.tolist(),
                        slip=[m['health'][k]['drift_mm'] for k in lab.ARMS],deep=[len(deep[k]) for k in lab.ARMS])
            path.append(item)
            if t>START:
                actual = score['physical']['samples'][t-START-1]
                check(t==actual['tick'] and item['mm']==actual['mm'] and all(
                      item['deep'][j]==actual[k]['deep'] and abs(item['slip'][j]-actual[k]['drift_mm'])<1.e-6
                      for j,k in enumerate(lab.ARMS)),'different support readout')
        physical = score['physical']
        check(path[0]['s']==physical['initial'] and path[-1]['s']==physical['final']
              and path[MIDPOINT-START]['s']==physical['windows']['middle'][-1],'width disagreement')
        ok = all(v['action']=='in_band' for q in physical['windows']['end'] for v in q.values())
        view = score['views']['middle']
        candidate = requests[name]
        check(candidate['images']==score['views']['end']['images'],'unpaired final image')
        final = score['views']['end']['choice']['return_sides']
        if exp.ID==trial.ID:
            check(candidate['request']==final,'different second read')
        # On v1 the repeat study re-read the frames with the dense reader. Apply
        # the cycle-only veto here directly to the actual v1 proposal.
        last = predictions[name]['end']
        filtered = repeat.evaluate(last['screen'],final)['cycle']
        output.append(dict(choice=view['choice'],levels=len(view['increment']['levels']),final=final,filtered=filtered,
            action=score['action'],ms=score['ms'],ok=ok,frames=frames,path=path))
    return output


def render(pin):
    old = read(trial.SPEC)['summary']
    first,last = snapshot(trial.paired,old),snapshot(trial,pin)
    pairs = list(zip(first,last,strict=True))
    for a,b in pairs:
        check(a['path'][:7]==b['path'][:7] and all(a['frames'][k]==b['frames'][k] for k in (START,MIDPOINT)),
              'unmatched images or trajectories')
    data = json.dumps(pairs,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    check('</script' not in data.lower() and data.count('data:image/png;base64,')==48,'invalid image stream')
    return PAGE.replace('__REPEAT__',DIAGNOSTIC).replace('__OLD__',old).replace('__NEW__',pin).replace('__DATA__',data)


if __name__=='__main__':
    check(len(sys.argv)==2,'expected sealed summary')
    page = render(sys.argv[1])
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    print(DEST,DEST.stat().st_size,sha(DEST))
