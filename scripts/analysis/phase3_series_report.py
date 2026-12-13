"""Offline, self-contained evidence viewer for the paired marked-coupon runs."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from phase3_late_alignment import base, camera, check, optics


def photo(payload):
    return 'data:image/png;base64,'+base64.b64encode(payload).decode('ascii')


def frame(folder, key, meta):
    with camera.file_for(folder, key, meta) as f:
        rgb = f['rgb']
        check(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'not an RGB exposure')
        # Encode the sensor's RGB array losslessly without modifying pixels.
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, format='PNG', compress_level=2)
    return photo(stream.getvalue())


def describe(root, doc, row):
    mode, name = row['mode'], row['name']
    check(mode in ('fixed', 'feedback') and name in ('trial_e_minus', 'near_f_plus'), 'unregistered case')
    folder = root/mode/name
    r = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    d = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    check(r['run_sha256'] == row['run_sha256'] and r['mode'] == mode and name == r['scenario']
          and r['batch_sha256'] == base.sha256(folder.parent/'registration.json')
          and d['closures'] == row['closures'] and row['support']['steps'] == len(r['tracking']),
          'audit binding')
    optics.verify(folder/'final.json', r['final_sha256'])
    views = []
    for file, title in [('01_loaded.png', '双钳预拉'), ('01_loaded_reverse.png', '预拉背面')]:
        if (folder/file).is_file():
            views.append(dict(title=title, image=photo((folder/file).read_bytes()), source=file,
                              detail='仿真概览图，供观察夹持位置', sha=base.sha256(folder/file)))
    for key, meta in d['captures'].items():
        if key in d['receipts']:
            rec = d['receipts'][key]
            n = rec['prefix']
            caption = '拒绝确认' if n is None else ('切前完整' if n == 0 else f'确认 {n} 行')
            detail = '主视角复核 · '+rec['verdict']
        elif not meta['closed']:
            caption = f"第 {meta['closures']+1} 刀张开"
            detail = '闭合前工作视角'
        else:
            continue
        views.append(dict(title=caption, image=frame(folder, key, meta), source=key, detail=detail,
                          sha=meta['sha256']))
    if (folder/'11_clear.png').is_file():
        views.append(dict(title='释放后', image=photo((folder/'11_clear.png').read_bytes()),
                          detail='仿真概览图，供观察撤回位置', source='11_clear.png',
                          sha=base.sha256(folder/'11_clear.png')))
    series = [[round(item['time_s'], 3), round(item['strain'], 6), round(item['pull_mm'], 6),
               round(item['psm1']['deepest_mm'], 5), round(item['psm3']['deepest_mm'], 5),
               item['closures']] for item in r['tracking']]
    return dict(name=name, mode=mode, thickness='0.575' if name == 'trial_e_minus' else '0.685',
                verified=row['verified'], progress=row['progress'], lost=row['final']['newly_dead_edges'],
                off=len(row['off_centre']), trigger=row['support']['triggers'], gate=row['gates'],
                sha=row['run_sha256'], series=series, views=views, reason=row['reason'])


def build(root, summary, out):
    doc = base.load(summary)
    optics.verify(root/'registration.json', doc['registration_sha256'])
    check(len(doc['cases']) == 4 and len(doc['pairs']) == 2, 'requires both complete audit arms')
    data = [describe(root, doc, row) for row in doc['cases']]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    with out.open('x', encoding='utf8', newline='\n') as f:
        f.write(PAGE.replace('__RUNS__', payload).replace('__HASH__', base.sha256(summary)))


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 3 · 双钳牵拉与视觉切割</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:30px 4%;max-width:1390px;color:#183439;background:#f3f6f5;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:28px;margin:0}h2{font-size:17px;margin:0}
p{margin:7px 0}header,nav,main,.series{display:flex;flex-wrap:wrap;gap:12px}header{justify-content:space-between;
align-items:center}nav{margin:17px 0}button{color:#184c50;border:1px solid #bdd0cc;background:white;
border-radius:6px;padding:9px 13px;cursor:pointer;font:inherit}button[aria-pressed=true]{background:#115d5a;
border-color:#115d5a;color:white}button:hover{border-color:#184c50}section,aside{background:white;
border-radius:10px;padding:16px;border:1px solid #dae4e3}section{flex:2;min-width:0}aside{flex:1;min-width:300px}
#shot{width:100%;height:auto;display:block;cursor:zoom-in}#stage{overflow:auto;background:#142626;border-radius:5px}
#stage.zoom{max-height:72vh}#stage.zoom img{width:auto;max-width:none;cursor:zoom-out}
small,footer{color:#526e70;overflow-wrap:anywhere}footer{margin-top:17px;font-size:12px}
#stats{font-size:17px;color:#164f52;margin:6px 0 13px}#status{font-size:18px;font-weight:700}
svg{width:100%;display:block}#steps button{font-size:13px;padding:5px 10px}
#steps{gap:7px;margin:10px 0}.series{justify-content:space-between}#scrub{width:100%;accent-color:#115d5a}
@media(max-width:850px){main{display:block}aside{min-width:0;margin-top:14px}body{padding:15px}}
</style>
<header><h1>Phase 3 · 双钳牵拉与视觉切割</h1><span id="status"></span></header>
<p>带印记的非解剖试片 · CoppeliaSim 仿真 · 全部数值来自模型，未测量实际拉力</p>
<nav id="runs"></nav><main><section><h2 id="title"></h2><nav id="steps"></nav>
<div id="stage"><img id="shot" alt="仿真采集画面"></div><p id="caption"></p>
<small id="source"></small></section>
<aside><h2>独立复核</h2><div id="stats"></div><h2>逐步监测</h2>
<div id="plots"></div><input id="scrub" type="range" min="0" aria-label="选择监测步">
<div id="read"></div><small>竖线表示实际闭合。虚线为参考值。深度取每把钳当步最深的双面受压点。滑块只改变曲线读数。</small></aside></main>
<footer>审核摘要 SHA-256 · __HASH__</footer>
<script>
const rows=__RUNS__, el=id=>document.getElementById(id);
const mode=x=>x.mode==='fixed'?'固定牵拉':'反馈牵拉';
let row;
function buttons(id,names,idx,select){
 const box=el(id);box.replaceChildren();
 names.forEach((s,i)=>{const b=document.createElement('button');b.textContent=s;
 b.setAttribute('aria-pressed',i===idx);b.onclick=()=>select(i);box.append(b)})
}
function view(idx){
 const v=row.views[idx];buttons('steps',row.views.map(a=>a.title),idx,view);
 el('stage').className='';el('shot').src=v.image;el('shot').alt=v.title;
 el('title').textContent=v.title+' · '+v.detail;
 el('caption').textContent='点击查看原始像素，再次点击缩回';
 el('source').textContent=v.source+' · SHA-256 '+v.sha;
}
function curves(){
 const a=row.series, k=Number(el('scrub').value), x=i=>8+344*i/(a.length-1), r=a[k];
 el('plots').replaceChildren();
 for(const [j,label,ref] of [[1,'模型应变',.11],[2,'单侧牵拉量（mm）',null],[3,'PSM1 抓持深度（mm）',2.5],[4,'PSM3 抓持深度（mm）',2.5]]){
  const values=a.map(p=>p[j]),lo=Math.min(...values,ref??0),hi=Math.max(...values,ref??.2);
  const scale=v=>66-55*(v-lo)/Math.max(hi-lo,.00001);
  const div=document.createElement('div');
  const stamps=a.map((p,i)=>i&&p[5]!==a[i-1][5]?'<path d="M'+x(i)+' 4v68" stroke="#acc4c4"/>':'').join('');
  const points=values.map((v,i)=>x(i)+','+scale(v)).join(' ');
  div.innerHTML='<div class="series"><span>'+label+'</span><b>'+r[j].toFixed(4)+'</b></div>'+
  '<svg viewBox="0 0 360 78" aria-hidden="true"><rect width="360" height="78" fill="#f4f8f7"/>'+stamps+
  (ref===null?'':'<path d="M8 '+scale(ref)+'h344" stroke="#b7772d" stroke-dasharray="5 4"/>')+
  '<polyline fill="none" stroke="#137d77" stroke-width="1.6" points="'+points+'"/>'+
  '<path d="M'+x(k)+' 4v68" stroke="#293c54"/><circle r="3" fill="#293c54" cx="'+x(k)+'" cy="'+scale(r[j])+'"/></svg>';
  el('plots').append(div);
 }
 el('read').textContent='第 '+(k+1)+' / '+a.length+' 步 · 仿真时间 '+r[0].toFixed(2)+' s · 已闭合 '+r[5]+' 次';
}
function choose(idx){
 row=rows[idx];buttons('runs',rows.map(x=>x.thickness+' mm · '+mode(x)),idx,choose);
 el('status').textContent='九行闭环通过 '+rows.filter(x=>x.verified).length+' / 4';
 el('stats').textContent=(row.verified?'已通过':'未完成')+' · '+row.progress.map(n=>n??'未知').join(' → ')+
 ' 行，断开 '+row.lost+' 条，其中中心外 '+row.off+' 条。牵拉调节 '+row.trigger+' 次。'+
 (row.gate.withdrawal?'已闭合撤回。':'未确认撤回。')+(row.gate.release?'已释放。':'未确认释放。')+
 (row.reason||'');
 el('scrub').max=row.series.length-1;el('scrub').value=el('scrub').max;curves();
 view(Math.max(0,row.views.length-1-(row.gate.release?1:0)));
}
el('shot').onclick=()=>{const e=el('stage');e.classList.toggle('zoom');
 e.scrollLeft=(e.scrollWidth-e.clientWidth)/2;e.scrollTop=(e.scrollHeight-e.clientHeight)/2};
el('scrub').oninput=curves;choose(2);
</script></html>"""


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.summary, args.out)
