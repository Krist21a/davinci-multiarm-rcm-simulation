"""Show the eight sealed optical histories by phase. No overlay or interpolated shutter."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
import phase4_exchange_error as diag
from phase4_exchange_error import DATA,HOME,SLOTS,read,sha,check,source

OLD,NEW = diag.PINS
PIN = 'dff3cc3b1a5fc60b6a7a2ff47b65bbacc9f4d6ccef0a7a00cb2420260dab65c8'
JAW = '44793480c0c71e424ec46aeeac09f24d140744e8462085e0c27af682ccb693ca'
DEST = DATA/(NEW+'_viewer')/'index.html'
LABELS = ['0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨']
PHASES = {**{'recovery_'+str(i):'恢复观察 '+str(i+1) for i in range(8)},
          **{a+'_'+b:x+' · '+y for a,x in [('third','第三刀'),('fourth','第四刀')]
             for b,y in zip(source.LATE,['接近','复拍','调位','调位复核','切后','停靠'],strict=True)}}

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>双钳回松实验 · 四组配对记录</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef1ef;color:#16363c;font:15px/1.55 'Microsoft YaHei UI',system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(94%,1280px);margin:auto}header{background:#102f36;color:white;padding:23px 0}header small{color:#91ddc9;letter-spacing:.12em}
h1{margin:5px 0;font-size:clamp(23px,3vw,31px)}h2{font-size:20px;margin:0}p{margin:.35em 0}nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:16px 0}
button,select{font:inherit;cursor:pointer;padding:6px 10px;background:white;color:inherit;border:1px solid #b2c5c5;border-radius:5px}
button[aria-pressed=true]{background:#086b64;color:white;border-color:#086b64}select{margin-left:auto}
#pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}article{background:white;border-radius:9px;padding:15px;min-width:0}
article:first-child{border-top:4px solid #17776f}article+article{border-top:4px solid #bd641d}
h2 span{font-size:14px;font-weight:400;float:right}small,footer{color:#48646a}strong{color:#01645d}.stop{color:#a34710}
img{width:100%;height:auto;display:block;cursor:zoom-in}.photo{max-height:58vh;overflow:auto;background:#10181b;margin:10px 0}
.photo.big img{width:auto;cursor:zoom-out}.empty{margin-top:14px;background:#f2f5f4;padding:22px}
table{width:100%;border-collapse:collapse;margin:10px 0;font-size:14px;text-align:right}td,th{border-bottom:1px solid #e1e9e9;padding:5px 2px}td:first-child,th:first-child{text-align:left}
aside{margin-top:12px;background:#f4f7f6;padding:12px}footer{font-size:13px;overflow-wrap:anywhere;margin:16px 0 25px}
@media(max-width:780px){#pair{grid-template-columns:1fr}select{margin-left:0}body{font-size:14px}}
</style></head><body>
<header><div><small>PHASE 4.7　/　无标记仿真　/　配对开发实验</small><h1>双钳回松后，第三刀能否继续</h1>
<p>四个起点的前 353 步相同条件配对。静止组 4/4 完成第三刀，回松组 2/4 恢复接近、0/4 完成第三刀。</p></div></header>
<main><nav id="bar" aria-label="选择起点"><select id="phase" aria-label="比较环节"></select></nav>
<p id="tip"></p><div id="pair"></div>
<footer>横向读数仅作观察，材料复算只用于事后评分。表中材料基准为第 4 至 7 行的左侧跨度，误差分解另按各分支实际判读行计算。正值表示相对加载时变窄，负值表示变宽。允许范围为 ±0.12 mm。末刀切开后只做被动确认，不再依据局部宽度牵拉。<br>
本页只展示实际曝光的恢复、闭剪接近、调位和切后阶段。恢复序号表示观察次序，各组动作和时刻可能不同。点图切换原尺寸。七次停机中两次调位的材料历史相同。<br>核验摘要　__PIN__</footer></main>
<script>
const data=__DATA__, phases=__PHASES__, $=id=>document.getElementById(id), select=$('phase');
const fmt=v=>v===null?'—':(v>0?'+':'')+v.toFixed(4);
const names={in_band:'正常',overstretch_veto:'过拉',would_pull:'需要回拉',missing:'拒读',dispersion:'离散过大'};
let slot=2;
function card(row,side,k){
 const f=k==='last'?row.frames[row.last]:row.frames[k];
 let html='<article><h2>'+(side?'每钳回松 1.5 mm':'静止对照')+'<span>'+row.steps+' 步　'+row.cut+'/18 条</span></h2>';
 html+='<p><strong class="'+(row.ok?'':'stop')+'">'+(row.ok?'完成撤回及释放':'停在'+phases[row.last])+'</strong>　每钳主动回拉 '+row.pull.toFixed(2)+' mm</p>';
 if(!f)return html+'<div class="empty">该轨迹没有这一阶段的曝光。</div></article>';
 html+='<small>'+phases[f.key]+'　·　第 '+f.tick+' 步'+(f.key.startsWith('fourth_p')?'　·　被动观察':'')+'</small><div class="photo">'+f.photo+'</div>';
 function line(t,m){return '<tr><td>'+t+'</td><td>'+fmt(m.mm)+'</td><td>'+names[m.action]+'</td><td>'+m.rows.join(' ')+'</td></tr>'}
 html+='<table><tr><th>左侧跨度</th><th>亏量 mm</th><th>分类</th><th>行</th></tr>'+line('控制器记录',f.recorded)+line('钳口横向',f.jaw)+line('材料复算',f.ref)+'</table>';
 if(f.diag){
   html+='<aside><b>停机时的分支比较</b>';
   for(const [source,m] of Object.entries(f.diag)){
     const title={independent:'当前图定位',tracked:'加载图跟踪',hd:'高清原读数'}[source];
     const term={outer_ray:'外侧视线',outer_depth:'外侧深度',inner_ray:'内侧视线',inner_depth:'内侧深度'}[m.dominant];
     html+='<p>'+title+'使用第 '+m.rows.join('、')+' 行，估计 '+fmt(m.estimated.mm)+' mm，同位置材料 '+fmt(m.actual.mm)+' mm。最大误差项为'+term+' '+fmt(m.error[m.dominant])+' mm。</p>';
   }
   html+='</aside>';
 }
 return html+'</article>';
}
function draw(){
 const k=select.value;
 $('pair').innerHTML=data[slot].pair.map((v,i)=>card(v,i,k)).join('');
 $('tip').textContent=k==='last'?'左右分别为最后一次所列观察，可能处于不同阶段。':'按同一观察环节比较。未拍摄的画面留空。';
 document.querySelectorAll('.photo').forEach(el=>el.onclick=()=>el.classList.toggle('big'));
}
function choose(i){
 slot=i;
 const x=data[i];
 document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
 select.innerHTML='<option value="last">各自最后一帧</option>'+Object.entries(phases).filter(([k])=>x.pair.some(r=>r.frames[k])).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
 select.value='last';draw();
}
data.forEach((row,i)=>{let b=document.createElement('button');b.textContent=row.name;b.onclick=()=>choose(i);$('bar').insertBefore(b,select)});
select.onchange=draw;choose(slot);
</script></body></html>
"""


def verified(folder,pin):
    s = read(folder/'summary.json')
    check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==s['scores'],'changed score')
    return read(folder/'scores.json')


def build():
    stops = verified(HOME/diag.ID,PIN)
    check(read(HOME/diag.ID/'start.json')==diag.plan(),'changed diagnosis')
    batches = {name:verified(HOME/name/'recovery',pin) for name,pin in diag.PINS.items()}
    optics = {OLD:verified(HOME/source.ID,JAW)[OLD],NEW:verified(HOME/NEW/'observation',diag.OBS)}
    data = []
    for slot,label,band in zip(SLOTS,LABELS,[.0005,.0001,.0015,None],strict=True):
        pair = [None,None]
        for name in (OLD,NEW):
            d = batches[name][slot]
            study = HOME/name
            check(read(study/'registration.json')['probes'][slot]['band']==band and
                  sha(study/'lock.json')==sha(DATA/name/'lock.json'),'changed source')
            files = read(study/'lock.json')
            record = optics[name][slot]
            stop = stops[name+'/'+slot]
            frames = {}
            for frame in record['frames']:
                key = frame['key']
                rel = slot+'/'+key+'.npz'
                check(key in PHASES and key not in frames,'bad optical key')
                diag_row = stop['tests'] if stop and stop['key']==key else None
                photo = image(DATA/name/rel,files[rel],label+' '+PHASES[key])
                frames[key] = dict(key=key,tick=frame['tick'],photo=photo,diag=diag_row,ref=frame['reference'],
                                   recorded=frame['methods']['recorded'],jaw=frame['methods']['jaw_axis'])
            last = list(frames)[-1]
            check((d['verified'] and stop is None and last=='fourth_park') or
                  (not d['verified'] and stop and stop['key']==last and frames[last]['tick']==stop['tick']),
                  'incorrect final view')
            recovery = d['recovery']
            side = int(recovery['injected'])
            check(pair[side] is None,'repeated condition')
            pair[side] = dict(last=last,frames=frames,steps=d['support']['steps'],cut=d['damage']['lost'],
                              ok=d['verified'],pull=recovery['requested_mm'])
        data.append(dict(name=label,pair=pair))
    check(sum(len(r['frames']) for d in data for r in d['pair'])==59,'missing exposure')
    text = json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    check('</script' not in text.lower(),'invalid payload')
    return PAGE.replace('__PIN__',PIN).replace('__PHASES__',json.dumps(PHASES,ensure_ascii=False)).replace('__DATA__',text)


if __name__=='__main__':
    page = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf-8',newline='\n') as output:
        output.write(page)
    print(DEST,DEST.stat().st_size,sha(DEST))
