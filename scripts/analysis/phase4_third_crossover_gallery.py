"""Read-only inspection of verified third-park camera pairs. Uses the original RGB values."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
import phase4_third_fixture_gallery as original
from phase4_third_crossover_audit import HOME,SLOTS,read,sha,check,KEY,KEYS,summarize
from phase4_global_change_audit import DATA,ID as GLOBAL,summarize as summary

ID = 'phase4_third_crossover_v1'
PIN = '0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9'
GLOBAL_PIN = '93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6'
DEST = DATA/(ID+'_viewer')/'index.html'
LABELS = ('0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨')
NAMES = {'hold':'静止','both_out':'双钳外移','left_out':'左钳外移','right_out':'右钳外移'}

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一起点的左右钳交换对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#192e41;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto;padding:24px 3% 45px}header{color:#196e71;font-size:14px;font-weight:700}
h1{font-size:clamp(22px,3vw,34px);margin:.3em 0}p{margin:.35em 0 1em;color:#456075}
nav,section{display:flex;gap:12px;flex-wrap:wrap}nav{margin-bottom:16px}
article{background:white;border:1px solid #d7e0e7;border-radius:10px;flex:1;min-width:min(420px,100%);padding:14px}
button{border-radius:8px;padding:10px 15px;background:white;border:1px solid #b9c9d7;font:inherit;cursor:pointer;color:inherit}
button[aria-pressed=true]{color:white;background:#155b63;border-color:#155b63}
.photo{background:#1c2531;overflow:auto;aspect-ratio:1152 / 1088;cursor:zoom-in}
.photo img{width:100%;height:auto;display:block}.zoom img{width:auto;height:auto;max-width:none}.zoom{cursor:zoom-out}
h2{font-size:17px;margin:0 0 10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e2e9ef;padding:6px 3px}td:first-child,th:first-child{text-align:left}
th{font-weight:500;color:#537084}.ref{background:#e8f2f2;font-weight:600}.miss{color:#a44114;font-weight:600}
footer{font-size:13px;color:#52667a;overflow-wrap:anywhere;margin-top:16px}#readback{background:#e1ebf1;padding:10px 15px;margin-bottom:14px}

.wide .photo{aspect-ratio:4 / 3}select{padding:7px;color:inherit;background:white;font:inherit;border:1px solid #b9c9d7;border-radius:6px}label{display:block;margin-bottom:12px}
#brief{font-size:17px;color:#155b63;font-weight:600} .wide small{display:block;margin-top:10px}
</style>
<main><header>Phase 4.7　/　无标记仿真　/　同一起点的交叉对照</header>
<h1>同一起点，换一侧牵拉会怎样？</h1>
<p>每个起点的两次实验在第 463 步前保持相同的图像、接触和动作。移动端随后分六次外移 0.15 mm。选择导轨和对照方式，点击图像同步放大，左右可联动滚动。</p>
<nav id="controls"></nav>
<label>对照方式　<select id="mode"><option>同一起点 · 上轮和本轮的高清结果</option><option>本轮 · 动作前后的高清画面</option><option>本轮 · 动作前后的广角画面</option></select></label>
<div id="brief"></div><div id="readback" aria-live="polite"></div><section id="photos"></section>
<footer>单位为 mm。表中数值等于加载时的跨度减去当时的跨度，低于 −0.12 表示过拉，高于 +0.12 表示需要回拉。蓝底为评分时独立复算的材料值。褐色为与左区间材料分类不一致的视觉读数。广角图与对应高清图同时采集，显示范围更大。两幅图的差异不能直接证明夹持滑移。整片变化以停靠为零点，不能用于判定绝对支撑状态。全部研究读数均未参与动作。<br>核验摘要　__PIN__<br>整片变化　__GLOBAL__</footer></main>
<script>
const data=__DATA__,names={optical:'直接光学测点',plane:'正面平面',curved:'正面曲面',middle_plane:'中面平面',middle_curved:'中面曲面',jaw_axis:'钳口横向',fraction_transverse:'可见区间横向'};
const state={in_band:'正常',overstretch_veto:'过拉',would_pull:'需要回拉',missing:'缺读',dispersion:'离散过大'};
const get=id=>document.getElementById(id),fmt=n=>n==null?'—':(n>0?'+':'')+n.toFixed(4);
function panel(q,title){
 const row=(name,item,ref)=>'<tr class="'+(ref?'ref':item.action!==q.material.left.action?'miss':'')+'"><td>'+name+'</td><td>'+fmt(item.mm)+'</td><td>'+state[item.action]+'</td></tr>';
 return '<article><h2>'+title+'</h2><div class="photo">'+q.photo+'</div><table><thead><tr><th>测量方法</th><th>跨度亏量</th><th>判断</th></tr></thead><tbody>'+
 Object.entries(names).map(([k,title])=>row(title,q.methods[k],false)).join('')+
 ['左区间','右区间','整片'].map((v,i)=>row('材料 · '+v,q.material[['left','right','full'][i]],true)).join('')+'</tbody></table></article>';
}
let active=1;
function show(i){
 active=i;
 const x=data[i],m=get('mode').selectedIndex;
 document.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 get('brief').textContent='上轮 '+x.previous+'　→　本轮 '+x.current+'　｜　中央连接已断 14/18';
 get('readback').textContent='本轮相对停靠时的整片宽度亏量变化　视觉 '+fmt(x.estimated)+' mm　材料复算 '+fmt(x.truth)+' mm　｜　实测外移　左 '+fmt(x.travel[0])+' mm　右 '+fmt(x.travel[1])+' mm';
 const first=m===0?x.old:x.first, titles=[m===0?'上轮 · '+x.previous:'第 463 步 · 停靠','本轮 · '+x.current];
 get('photos').className=m===2?'wide':'';
 get('photos').innerHTML=panel({...first,photo:m===2?x.wide[0]:first.photo},titles[0])+panel({...x.last,photo:m===2?x.wide[1]:x.last.photo},titles[1]);
 const panes=[...document.querySelectorAll('.photo')];
 for(const p of panes){
   p.onclick=()=>panes.forEach(v=>v.classList.toggle('zoom'));
   p.onscroll=()=>{for(const v of panes)if(v!==p){v.scrollTop=p.scrollTop;v.scrollLeft=p.scrollLeft}};
 }
}
data.forEach((x,i)=>{const b=document.createElement('button');b.textContent=x.label;b.onclick=()=>show(i);get('controls').append(b)});
get('mode').onchange=()=>show(active);
show(active);
</script></html>"""

def build():
    rows = []
    current = HOME/ID/'fixture'
    parent = HOME/original.ID/'fixture'
    study = HOME/GLOBAL
    scores = read(current/'scores.json')
    old = read(parent/'scores.json')
    change = read(study/'scores.json')
    check(sha(current/'summary.json')==PIN and sha(parent/'summary.json')==original.PIN and
          sha(study/'summary.json')==GLOBAL_PIN and read(current/'summary.json')['scores']==sha(current/'scores.json')
          and read(parent/'summary.json')['scores']==sha(parent/'scores.json')
          and read(study/'summary.json')['scores']==sha(study/'scores.json')
          and summarize(scores)['crossover_passed'] and summary(change)['groups'][ID]['comparisons']==4,
          'unverified comparison')
    for path in (current,parent):
        check(sha(path.parent/'lock.json')==read(path/'summary.json')['physical'],'changed manifest')
    manifests = {batch:read(HOME/batch/'lock.json') for batch in (ID,original.ID)}
    for name,label in zip(SLOTS,LABELS,strict=True):
        item = scores[name]
        previous,now = NAMES[old[name]['order']],NAMES[item['order']]
        def photo(batch,key,title):
            file = name+'/'+key+'.npz'
            return image(DATA/batch/file,manifests[batch][file],label+'，'+title)
        def panel(batch,record,k,section,title):
            return dict(methods=record['views'][k]['methods'],material=record['physical'][section],
                        photo=photo(batch,k,title))
        x = change[ID][name]
        check([s['digest'] for s in item['wide']['shots']]==x['images'][2::2] and
              [s['paired'] for s in item['wide']['shots']]==x['images'][1::2],'different optical pairs')
        f, = x['frames']
        rows.append(dict(label=label,previous=previous,current=now,
            first=panel(ID,item,'third_park','initial','停靠'),
            old=panel(original.ID,old[name],KEY,'final','上轮'+previous),
            last=panel(ID,item,KEY,'final','本轮'+now),
            wide=[photo(ID,k,'广角'+t) for k,t in zip(KEYS,('停靠',now),strict=True)],
            travel=item['physical']['samples'][-1]['mm'],
            estimated=f['results']['jaw_texture']['mm'],truth=f['relative']['full']['mm']))
    return HTML.replace('__PIN__',PIN).replace('__GLOBAL__',GLOBAL_PIN).replace(
        '__DATA__',json.dumps(rows,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    page = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    check(DEST.read_text(encoding='utf8')==page and page.count('data:image/png;base64,')==20,'incomplete export')
    print(DEST,sha(DEST))
