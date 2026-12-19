"""Read-only inspection of verified third-park camera pairs. Uses the original RGB values."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
from phase4_chain_gallery import image
from phase4_third_fixture_audit import HOME,DATA,SLOTS,read,sha,check,KEY,summarize

ID = 'phase4_third_fixture_v3'
PIN = '5c563f1d3a185e76bb6d6f1402455792c1f48e839f8936c98f845ce51abdeb7f'
DEST = DATA/(ID+'_viewer')/'index.html'
LABELS = ('静止 · 0.5 mm 导轨','左钳外移 · 0.1 mm 导轨','右钳外移 · 1.5 mm 导轨','双钳外移 · 无导轨')

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三刀停靠后的双钳校准</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#192e41;font:15px/1.6 "Microsoft YaHei",sans-serif}
main{max-width:1260px;margin:auto;padding:24px 3% 45px}header{color:#196e71;font-size:14px;font-weight:700}
h1{font-size:clamp(22px,3vw,34px);margin:.3em 0}p{margin:.35em 0 1em;color:#456075}
nav,section{display:flex;gap:12px;flex-wrap:wrap}nav{margin-bottom:16px}
article{background:white;border:1px solid #d7e0e7;border-radius:10px;flex:1;min-width:min(420px,100%);padding:14px}
button{border-radius:8px;padding:10px 15px;background:white;border:1px solid #b9c9d7;font:inherit;cursor:pointer;color:inherit}
button[aria-pressed=true]{color:white;background:#155b63;border-color:#155b63}
.photo{background:#1c2531;overflow:auto;aspect-ratio:1152 / 1088;cursor:zoom-in}
.photo img{width:100%;height:auto;display:block}.zoom img{width:1152px;height:1088px;max-width:none}.zoom{cursor:zoom-out}
h2{font-size:17px;margin:0 0 10px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e2e9ef;padding:6px 3px}td:first-child,th:first-child{text-align:left}
th{font-weight:500;color:#537084}.ref{background:#e8f2f2;font-weight:600}.miss{color:#a44114;font-weight:600}
footer{font-size:13px;color:#52667a;overflow-wrap:anywhere;margin-top:16px}#readback{background:#e1ebf1;padding:10px 15px;margin-bottom:14px}
</style>
<main><header>Phase 4.7　/　无标记仿真　/　配对开发实验</header>
<h1>第三刀停靠后，视觉能否看出过拉？</h1>
<p>每个移动端预设外移 0.15 mm，静止组走过相同的 12 个仿真步。两幅图分别采集。点图查看原尺寸，滚动一侧可同步查看另一侧。表格中的读数没有驱动动作。</p>
<nav id="controls"></nav><div id="readback" aria-live="polite"></div><section id="photos"></section>
<footer>单位为 mm。跨度亏量等于加载时的测量值减去当前值，低于 −0.12 表示过拉，高于 +0.12 表示需要回拉。蓝底为独立材料复算，褐色标出与左区间四行复算不一致的判断。缺读保留为空。右钳受遮挡时，图像本身不能证明其是否滑移。四个条件的导轨和噪声也有区别，须在同一条轨迹内比较。<br>核验摘要　__PIN__</footer></main>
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
function show(i){
 const x=data[i];
 document.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 get('readback').textContent='实际外移　左钳 '+fmt(x.travel[0])+' mm　右钳 '+fmt(x.travel[1])+' mm　｜　滑移峰值 '+x.slip.toFixed(4)+' mm　｜　最少深接触点　左 '+x.deep[0]+'　右 '+x.deep[1]+'　｜　中央连接已断 14/18';
 get('photos').innerHTML=panel(x.first,'第 463 步 · 第三刀停靠')+panel(x.last,'第 475 步 · 校准后');
 const panes=[...document.querySelectorAll('.photo')];
 for(const p of panes){
   p.onclick=()=>panes.forEach(v=>v.classList.toggle('zoom'));
   p.onscroll=()=>{for(const v of panes)if(v!==p){v.scrollTop=p.scrollTop;v.scrollLeft=p.scrollLeft}};
 }
}
data.forEach((x,i)=>{const b=document.createElement('button');b.textContent=x.label;b.onclick=()=>show(i);get('controls').append(b)});
show(0);
</script></html>"""

def build():
    folder = HOME/ID
    record = folder/'fixture'
    files = read(folder/'lock.json')
    score = read(record/'scores.json')
    meta = read(record/'summary.json')
    check(sha(record/'summary.json')==PIN and meta==dict(summarize(score),lock=sha(record/'lock.json'),
          physical=sha(folder/'lock.json'),scores=sha(record/'scores.json')) and meta['paired']==4,
          'only verified pairs may be displayed')
    rows = []
    for name,label in zip(SLOTS,LABELS,strict=True):
        item = score[name]
        q = item['physical']
        samples = q['samples']
        def panel(k,section):
            path = name+'/'+k+'.npz'
            return dict(methods=item['views'][k]['methods'],material=q[section],
                        photo=image(DATA/ID/path,files[path],label+('，停靠' if k=='third_park' else '，校准后')))
        rows.append(dict(label=label,first=panel('third_park','initial'),last=panel(KEY,'final'),
            travel=samples[-1]['mm'],slip=max(t[a]['drift_mm'] for t in samples for a in ('psm1','psm3')),
            deep=[min(t[a]['deep'] for t in samples) for a in ('psm1','psm3')]))
    return HTML.replace('__PIN__',PIN).replace('__DATA__',json.dumps(rows,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    page = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(page)
    check(DEST.read_text(encoding='utf8')==page and page.count('data:image/png;base64,')==8,'incomplete export')
    print(DEST,sha(DEST))
