"""Inspect the two unmarked sensor images at each actual step. Original pixels stay intact."""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','tests','vision','learn','build')]
from phase4_chain_gallery import image
import phase4_dual_confirmation_audit as audit
import phase4_stationary_support_confirmation as secondary
from phase4_dual_confirmation_audit import HOME,DATA,read,sha,check,SLOTS

ID = 'phase4_dual_confirmation_v2'
PIN = '357e1338d826863040348bcccd77053101137b2809fc20b1a63ddb77ea09a479'
STUDY = 'b083c4afe1aa42d55333e814ceec4d7391567a245a9a8221c71ee62af3e9a7ff'
DEST = DATA/(ID+'_viewer')/'index.html'
LABELS = ('0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨')
HTML = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>大幅回松后的双视角确认</title>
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
<main><header>Phase 4.7　/　无标记仿真　/　四条配对回松轨迹</header>
<h1>大幅回松后，双钳何时回位？</h1>
<p>第二刀后，每钳向内移动 1.5 mm。按导轨和仿真步查看同步原图。点击图像可按原始像素查看。回拉量按单钳显示。下方标出整片变化的经验范围，不能据此判断钳口是否滑移。</p>
<nav id="controls"></nav><div id="history"></div>
<nav id="steps"></nav><div id="readback" aria-live="polite"><span id="status"></span><div id="value"></div></div>
<section>
<article><h2>高清工作图 · 局部支撑</h2><div class="photo" id="hd"></div></article>
<article><h2>同一时刻的广角图 · 双侧器械</h2><div class="photo" id="wide"></div><div id="metrics"></div></article>
</section><footer>向内为正，外移为负。整片变化相对第二刀停靠时刻。材料复算只在图像结果封存后进行。表中局部与整片联合检查为离线分析。两次回位确认前，双视角只能否决原动作。第三刀调位时仅记录广角图。该实验使用非解剖测试片。<br>双视角核验　__PIN__<br>静止判据　__STUDY__</footer></main>
<script>
const data=__DATA__,get=id=>document.getElementById(id);
const directions={quiet:'在静止区间内',inward:'内收',outward:'外移',unresolved:'未决'};
const readings={inconsistent:'局部读数冲突',conflict:'局部读数冲突',in_band:'正常',would_pull:'需要回拉',missing:'证据不足',dispersion:'离散过大',overstretch_veto:'过拉否决'};
const steps={RECOVER_TENSION:'请求回拉',CONFIRM_SECOND_READ:'第一次回位确认',COMPLETE:'第二次回位确认'};
const stages={third_near:'第三刀接近',third_confirm:'第三刀接近复核',third_stage:'第三刀调位',third_settled:'第三刀调位复核',third_post:'第三刀闭剪后',third_park:'第三刀停靠',fourth_near:'第四刀接近',fourth_confirm:'第四刀接近复核',fourth_stage:'第四刀调位',fourth_settled:'第四刀调位复核',fourth_post:'第四刀闭剪后',fourth_park:'第四刀停靠'};
const num=x=>x==null?'缺读':(x>0?'+':'')+x.toFixed(4)+' mm';
function choose(bar,items,fn){
 const n=get(bar);n.replaceChildren();
 const list=items.map((label,i)=>{const b=document.createElement('button');b.textContent=label;
 b.onclick=()=>{list.forEach((x,k)=>x.setAttribute('aria-pressed',String(i===k)));fn(i)};n.append(b);return b});
 return list;
}
function show(x,i){
 const q=x.views[i];
 for(const name of ['hd','wide']){
   const p=get(name);p.classList.remove('zoom');p.innerHTML=q[name];p.scrollLeft=0;p.scrollTop=0;
   p.onclick=()=>p.classList.toggle('zoom');
 }
 let text='第二刀停靠 · 运动前参照',detail='本轮从同一张高清图及广角图开始测量后续变化。',table='';
 if(i>0){
   const state=q.transition?steps[q.transition]:stages[q.tag]||'恢复停止';
   text='第 '+q.tick+' 步　'+state+(q.request?'　每钳 '+q.request.toFixed(3)+' mm':'');
   if(q.stop)text+='　·　保护停止';
   detail='局部读数　'+(readings[q.local]||q.local||'无可用局部读数')+'　｜　双视角整片变化　'+directions[q.label]+(q.late?'（仅记录）':'');
   const cells=[['高清左钳与广角右侧纹理',num(q.optical)],['主读数的经验范围',q.bounds?q.bounds.map(num).join(' 至 '):'缺读'],['广角纹理估计',num(q.texture)],['广角轮廓估计',num(q.outline)],['材料复算的整片变化',num(q.truth)],['左钳实际内移',num(q.arms[0])],['右钳实际内移',num(q.arms[1])],['钳口横向读数',num(q.localJaw)],['正面可见区间读数',num(q.localStrip)],['局部与整片联合检查',q.stationary?'一致支持稳定':'证据不足或仍有变化']];
   table='<table>'+cells.map(([k,v])=>'<tr><td>'+k+'</td><td>'+v+'</td></tr>').join('')+'</table>';
 }
 get('status').textContent=text;get('status').className=q.stop?'stop':'quiet';
 get('value').textContent=detail;get('metrics').innerHTML=table;
}
function select(i){
 const x=data[i];
 get('history').textContent='本条共 '+x.total+' 步　｜　闭剪 '+x.bites+' 次　｜　中央连接已断 '+x.lost+'/18　｜　'+(x.restart?'恢复后已重启切割流程':'未重启切割流程');
 const buttons=choose('steps',x.views.map(v=>String(v.tick)),j=>show(x,j));
 buttons[x.views.length-1].onclick();
}
choose('controls',data.map(x=>x.label),select)[2].onclick();
</script></html>"""

def build():
    p = HOME/ID
    q = p/'dual'
    f = HOME/secondary.ID
    meta,t = read(q/'summary.json'),read(f/'summary.json')
    check(sha(q/'summary.json')==PIN==t['paired'] and sha(f/'summary.json')==STUDY
          and meta['scores']==sha(q/'scores.json') and t['scores']==sha(f/'scores.json')
          and meta['lock']==sha(q/'lock.json') and sha(p/'lock.json')==read(q/'start.json')['physical'],
          'unverified scores')
    raw = read(p/'lock.json')
    primary = read(q/'scores.json')
    other = read(f/'scores.json')
    check(audit.summarize(primary)['matched']==4 and secondary.summarize(other)['live']['n']==
          meta['recovery']['n']+meta['later']['n'],'incomplete evidence')
    data = []
    for name,label in zip(SLOTS,LABELS,strict=True):
        r = primary[name]
        def images(hd,wide,tick):
            def render(k):
                path = name+'/'+k+'.npz'
                return image(DATA/ID/path,raw[path],label+'，第 '+str(tick)+' 步，'+k)
            return dict(hd=render(hd),wide=render(wide),tick=tick)
        views = [images('second_park',audit.session.key(0),353)]
        for i,(v,a) in enumerate(zip(r['rows'],other[ID][name],strict=True)):
            hd = v['tag']
            late = 'accepted' not in v
            wide = 'dual_'+hd if late else audit.session.key(i+1)
            check(v['tick']==a['tick'] and a['images'][1]==v['images'][0] and hd==a['tag'],
                  'different optical inputs')
            views.append(dict(images(hd,wide,v['tick']),tag=hd,late=late,label=v['label'],local=v['local'],
                transition=v.get('transition'),request=v.get('requested_mm'),stop=not v.get('accepted',v.get('consumed')),
                optical=v['estimates']['jaw_texture'],arms=v['inward_mm'],truth=v['relative']['full']['mm'],
                stationary=a['consistent']['joint'],bounds=a['bounds'],texture=v['estimates']['wide_texture'],
                outline=v['estimates']['wide_outline'],localJaw=a['local']['jaw_axis']['mm'],
                localStrip=a['local']['fraction_transverse']['mm']))
        data.append(dict(label=label,views=views,total=r['steps'],bites=r['closures'],lost=r['lost'],restart=r['restarted']))
    html = HTML.replace('__PIN__',PIN).replace('__STUDY__',STUDY).replace(
        '__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False))
    check(html.count('data:image/png;base64,')==2*(4+t['live']['n']),'wrong number of images')
    return html


if __name__=='__main__':
    html = build()
    DEST.parent.mkdir(exist_ok=False)
    with DEST.open('x',encoding='utf8',newline='\n') as f:
        f.write(html)
    check(DEST.read_text(encoding='utf8')==html,'changed page')
    print(DEST,sha(DEST),html.count('data:image/png;base64,'))
