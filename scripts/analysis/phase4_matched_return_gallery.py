"""Standalone viewer of sealed physical traces. No camera synthesis or controller input."""
import json
import phase4_matched_return as study
from phase4_matched_return import HOME,DATA,ID,read,sha,check,SLOTS,PATHS,TARGETS

PIN = 'de6d90362f08fb405adf4045cf9117474bf2c497f749da4984820d7bf26032fe'
DEST = DATA/(ID+'_viewer')/'index.html'
HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>相同钳位，试片形变相同吗？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#1b3043;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:0 auto;padding:26px 4%}h1{font-size:clamp(21px,4vw,32px);margin:4px 0}
header{color:#18746c;font-size:14px;font-weight:600}article{border-radius:14px;background:#fff;border:1px solid #d4e4de;padding:14px 18px}
p{margin:7px 0 15px;color:#49606c}small,footer{display:block;color:#546b73;font-size:13px;overflow-wrap:anywhere;margin-top:12px}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:12px 0}
button,select{cursor:pointer;padding:6px 12px;font:inherit;color:#213c4b;background:white;border:1px solid #b6cbca;border-radius:8px}
button[aria-pressed=true]{background:#1c4957;color:white}input{accent-color:#1c4957;min-width:130px;flex:1}
.blue{color:#146697}.orange{color:#a34716}#chart{width:100%;overflow-x:auto}svg{display:block;width:100%;min-width:610px}
label{margin-right:8px}#summary{font-size:16px;font-weight:bold}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{border-bottom:1px solid #dfebe9;padding:7px 3px;text-align:right;font-size:14px}td:first-child,th:first-child{text-align:left}
th{color:#4b6370;font-weight:500}
</style>
<main><header>Phase 4.7　/　同终点物理对照　/　原模型隔离重放</header>
<h1>右钳停在同一位置，试片形变相同吗？</h1>
<p>第二刀后左钳保持不动。蓝线直接到达终点，橙线先外移 0.25 mm 再返回。两条路径同时到位，随后保持 20 步。图中数值来自仿真几何复核，未提供给视觉控制器。</p>
<nav id="targets">右钳净内收</nav>
<nav><label for="seed">初始记录</label><select id="seed"><option value="0">记录 1 · 初态 A</option><option selected value="1">记录 2 · 初态 B</option><option value="2">记录 3 · 初态 C</option><option value="3">记录 4 · 初态 C</option></select></nav>
<article>
<div id="summary" aria-live="polite"></div>
<nav><strong class="blue">━ 直接到位</strong>　<strong class="orange">┄ 先外移再返回</strong>　浅绿为原 ±0.12 mm 正常带</nav>
<div id="chart"></div>
<nav><label for="cursor" id="clock"></label><input type="range" min="1" max="49" value="29" id="cursor"></nav>
<nav id="times"></nav>
<table><thead><tr><th>路径</th><th>右钳内收 mm</th><th>整片收窄 mm</th><th>整片判定</th></tr></thead><tbody id="body"></tbody></table>
<small>两个图共用横轴。位移和宽度均相对第二刀停靠时刻，正值为内收或收窄。整片判定只描述该跨度，不能独自决定是否续剪。</small>
</article>
<footer>四条记录共三种不同初态，记录 3、4 重复。共 24 条规定钳位姿的物理重放，均未触发接触、滑移或撕裂报警。只研究非解剖仿真测试片，不涉及新增自主切割或真实组织力。<br>核验摘要　__PIN__</footer>
</main>
<script>
const traces=__DATA__, el=id=>document.getElementById(id);
let goal='2';
const palette=['#146697','#b14d12'], route=['直接到位','先外移再返回'];
function choices(id,names,select){
 const buttons=names.map((name,i)=>{const b=document.createElement('button');b.textContent=name;
 b.onclick=()=>select(i);el(id).append(b);return b});return buttons;
}
const a=choices('targets',['0 mm','0.10 mm','0.20 mm'],i=>{goal=String(i*2);draw()});
const b=choices('times',['到位时','保持 4 步','保持 20 步'],i=>{el('cursor').value=[29,33,49][i];draw()});
const fmt=v=>(v>0?'+':'')+v.toFixed(4);
function draw(){
 const t=+el('cursor').value, n=+el('seed').value, s=traces[n][goal], j=t-1;
 const left=76, right=856, X=i=>left+(right-left)*i/48;
 a.forEach((btn,i)=>btn.setAttribute('aria-pressed',String(goal==i*2)));
 b.forEach((btn,i)=>btn.setAttribute('aria-pressed',String([29,33,49][i]===t)));
 el('clock').textContent='第 '+t+' / 49 步';
 const gap=s[1][1][j]-s[0][1][j];
 el('summary').textContent=(t<29?'运动中':t===29?'同时到位':'到位后保持 '+(t-29)+' 步')+'　｜　整片收窄量之差（橙减蓝） '+fmt(gap)+' mm';
 let svg='<svg viewBox="0 0 890 390" role="img" aria-label="右钳位移和整片收窄量随步数变化">';
 for (let k=0;k<2;k++){
   const y0=98+k*186,Y=v=>y0-v*235;
   svg+='<text x="6" y="'+(y0-75)+'" fill="#1b3043" font-weight="600">'+['右钳向内位移 mm','整片收窄量 mm'][k]+'</text>';
   svg+='<rect x="'+left+'" y="'+Y(.12)+'" width="780" height="56.4" fill="#e4f3eb"/>';
   for (let v of [-.24,-.12,0,.12,.24]){
     svg+='<path d="M76 '+Y(v)+'H856" stroke="'+(v===0?'#76939c':'#c9d9d8')+'"/><text text-anchor="end" x="67" y="'+(Y(v)+5)+'" fill="#526977">'+v.toFixed(2)+'</text>';
   }
   for(let i of [0,12,20,28,32,48])svg+='<text text-anchor="middle" x="'+X(i)+'" y="'+(y0+83)+'" fill="#50636e">'+(i+1)+'</text>';
   svg+='<path d="M'+X(28)+' '+Y(.28)+'v132" stroke="#788e97" stroke-dasharray="3 4"/>';
   for(let l=0;l<2;l++){
     let vs=s[l][k];svg+='<polyline points="'+vs.map((v,i)=>X(i)+','+Y(v)).join(' ')+'" fill="none" stroke="'+palette[l]+'" stroke-width="3" stroke-dasharray="'+(l?'8 5':'none')+'"/>';
   }
   svg+='<path d="M'+X(j)+' '+Y(.28)+'v132" stroke="#172f40"/>';
   for(let l=0;l<2;l++)svg+='<circle cx="'+X(j)+'" cy="'+Y(s[l][k][j])+'" r="'+(6-l*2)+'" fill="'+palette[l]+'" stroke="white"/>';
 }
 el('chart').innerHTML=svg+'</svg>';
 el('body').innerHTML=s.map(([x,y,z],l)=>'<tr><td style="color:'+palette[l]+'">'+route[l]+'</td><td>'+fmt(x[j])+'</td><td>'+fmt(y[j])+'</td><td>'+({in_band:'带内',overstretch_veto:'过拉',would_pull:'收窄',dispersion:'离散'})[z[j]]+'</td></tr>').join('');
}
el('seed').onchange=el('cursor').oninput=draw;draw();
</script></html>"""


def build():
    folder = HOME/ID
    summary,rows,spec = [read(folder/(k+'.json')) for k in ('summary','scores','start')]
    detail = study.summarize(rows)
    check(sha(folder/'summary.json')==PIN and summary['scores']==sha(folder/'scores.json')
          and sha(folder/'lock.json')==summary['lock'] and read(folder/'lock.json')==study.lock()
          and read(study.OUT/'start.json')==spec and spec==study.plan()
          and all(summary[k]==v for k,v in detail.items()) and not detail['alarmed']
          and detail['unique_starts']==3 and rows[SLOTS[2]]['origin']==rows[SLOTS[3]]['origin'],
          'different study')
    records = read(study.OUT/'traces.json')['trials']
    data = []
    for name in SLOTS:
        item = {}
        for t in map(str,TARGETS):
            traces = item[t] = []
            for mode in PATHS:
                raw = records[name]['profiles'][t][mode]
                check(study.sample(raw)==rows[name]['profiles'][t][mode] and len(raw)==49,
                      'changed trajectory')
                for x in raw:
                    study.screen.old.validate(x['change'])
                traces.append([[v*spec['unit_mm'] for v in spec['paths'][t][mode]],
                               [x['change']['full']['mm'] for x in raw],
                               [x['change']['full']['action'] for x in raw]])
        data.append(item)
    return HTML.replace('__PIN__',PIN).replace('__DATA__',json.dumps(data,allow_nan=False))


if __name__=='__main__':
    page = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    check(DEST.read_text(encoding='utf8')==page,'changed page')
    print(DEST,sha(DEST))
