"""Inspect the two unmarked sensor images at each actual step. Original pixels stay intact."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','vision','learn','build')]
from phase4_chain_gallery import image
import phase4_stage_views_audit as audit
import phase4_shaft_transfer_audit as secondary
from phase4_stage_views_audit import HOME,read,sha,check,SLOTS,HD,WIDE
from phase4_shaft_transfer_audit import DATA

ID = 'phase4_stage_views_v1'
PIN = '9428c9e51ad5e248848400783ff8271a2a5fc68e89e6a4575ee41ea443d2483a'
STUDY = '3ca3b54e8a988176fcbaabc85f82c5d3eb9a138df9dea7b40942fc1644318f40'
DEST = DATA/(ID+'_viewer')/'index.html'
LABELS = ('保持原位','右钳外移','双钳内收','整体右移')
HTML = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三刀调位 · 双钳位移检查</title>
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


#wide{aspect-ratio:4/3}#steps{gap:6px}#steps button{font-size:14px;padding:5px 10px}
#steps button[aria-pressed=true]{background:#28455d}#status{font-weight:bold}
#history{font-size:14px;margin:8px 0 16px} .quiet{color:#145c51}.stop{color:#a44114}
</style>
<main><header>Phase 4.7　/　闭剪调位　/　四条实拍仿真轨迹</header>
<h1>两把钳子都动了，试片宽度会变吗？</h1>
<p>第三刀打开前，剪刀保持闭合。选取动作和时刻，查看同一时刻的两幅原图。表中各路读数独立列出，标定后的轮廓位移只用于对照。单击可按原始大小查看。</p>
<nav id="controls"></nav><nav id="steps"></nav>
<div id="readback" aria-live="polite"><b id="status"></b><div id="detail"></div></div>
<section>
<article><h2>高清工作图 · 钳口与试片</h2><div class="photo" id="hd"></div></article>
<article><h2>广角图 · 左右器械</h2><div class="photo" id="wide"></div><div id="metrics"></div></article>
</section><footer>每钳向内为正。钳子位移和整片宽度变化均以第 390 步为参照。局部跨度以加载图为参照。±0.12 mm 为原正常带。表内的标定只用历史动作，仿真位姿与材料仅在视觉封存后核验。仅供非解剖测试片开发分析，无切割或放行权限。<br>画面核验　__PIN__<br>标定对照　__STUDY__</footer></main>
<script>
const data=__DATA__,get=id=>document.getElementById(id);
const names={quiet:'正常带内',inward:'内收',outward:'外移',unresolved:'未决'};
const num=x=>x==null?'缺读':(x>0?'+':'')+x.toFixed(4);
function choose(bar,items,fn){
 const n=get(bar);n.replaceChildren();
 const list=items.map((label,i)=>{const b=document.createElement('button');b.textContent=label;
 b.onclick=()=>{list.forEach((x,k)=>x.setAttribute('aria-pressed',String(i===k)));fn(i)};n.append(b);return b});
 return list;
}
function show(x,i){
 const q=x.views[i];
 for(const name of ['hd','wide']){
  const p=get(name);p.classList.remove('zoom');p.innerHTML=q[name];p.scrollLeft=p.scrollTop=0;
  p.onclick=()=>p.classList.toggle('zoom');
 }
 const stage=['动作前','半程','终点'][i];
 let s='第 '+q.tick+' 步　'+stage+'　｜　'+x.label+'　｜　'+x.band;
 let info='以这对原图作为位移参照。剪刀已闭合，前两刀共切断 10/18 条中央连接。';
 let cells=[];
 if(i>0){
   s+='　｜　整片视觉判断　'+names[q.label]+'　｜　材料复算　'+names[q.target];
   info='整片收窄量　'+num(q.width)+' mm　｜　联合判据　'+(q.stationary?'支持正常':'未确认正常')+'　｜　含双钳实际位置的复核　'+(q.reference?'正常':'异常');
   cells=[['钳尖实际位移',q.arms],['广角纹理',q.raw],['纹理线性标定',q.linear],['纹理单调标定',q.mono],['广角轮廓',q.edge],['轮廓单调标定',q.best],['局部材料收窄量',q.chords]];
 }
 get('status').textContent=s;get('detail').textContent=info;
 get('metrics').innerHTML=i?'<table><tr><th>读数，单位 mm</th><th>左侧</th><th>右侧</th></tr>'+cells.map(([label,xy])=>'<tr><td>'+label+'</td>'+xy.map(v=>'<td>'+num(v)+'</td>').join('')+'</tr>').join('')+'</table>':'';
}
function select(i){
 const x=data[i];
 const buttons=choose('steps',['动作前 · 390','半程 · 396','终点 · 402'],j=>show(x,j));
 buttons[2].onclick();
}
choose('controls',data.map(x=>x.label),select)[1].onclick();
</script></html>"""


def build():
    p = HOME/ID
    q = p/'fixture'
    f = HOME/secondary.ID
    meta,t = read(q/'summary.json'),read(f/'summary.json')
    check(sha(q/'summary.json')==PIN==t['paired'] and sha(f/'summary.json')==STUDY
          and meta['scores']==sha(q/'scores.json') and t['scores']==sha(f/'scores.json')
          and meta['lock']==sha(q/'lock.json') and sha(p/'lock.json')==meta['physical'],
          'unverified scores')
    raw = read(p/'lock.json')
    primary = read(q/'scores.json')
    other = read(f/'scores.json')
    check(audit.summarize(primary)['matched']==4 and secondary.summarize(other)['current']['n']==16,
          'missing synchronised pair')
    data = []
    for name,label,band in zip(SLOTS,LABELS,('0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨'),strict=True):
        views = []
        for i,(hd,wide,row) in enumerate(zip(HD,WIDE,primary[name]['rows'],strict=True)):
            def render(k):
                path = name+'/'+k+'.npz'
                return image(DATA/ID/path,raw[path],label+'，第 '+str(row['tick'])+' 步，'+k)
            view = dict(tick=row['tick'],hd=render(hd),wide=render(wide))
            if i:
                a = other[ID][name][i-1]
                check(a['ids'][1]==row['images'][1] and a['actual']==row['arms'],'wrong exposure')
                arms = a['methods']
                view.update(arms=row['arms'],width=row['relative']['full']['mm'],label=row['label'],
                    target=row['target'],raw=arms['raw']['mm']['wide_texture'],
                    linear=arms['linear']['mm']['wide_texture'],mono=arms['monotone']['mm']['wide_texture'],
                    edge=arms['raw']['mm']['wide_outline'],best=arms['monotone']['mm']['wide_outline'],
                    stationary=row['consistent']['joint'],
                    reference=row['reference'],chords=[row['loaded'][k]['mm'] for k in ('left','right')])
            views.append(view)
        data.append(dict(label=label,band=band,views=views))
    html = HTML.replace('__PIN__',PIN).replace('__STUDY__',STUDY).replace(
        '__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False))
    check(html.count('data:image/png;base64,')==24,'wrong number of images')
    return html


if __name__=='__main__':
    html = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(html)
    check(DEST.read_text(encoding='utf8')==html,'changed page')
    print(DEST,sha(DEST),html.count('data:image/png;base64,'))
