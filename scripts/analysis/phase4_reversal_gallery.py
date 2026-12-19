"""Generate a standalone end-position comparison from sealed numerical records only."""
from html import escape
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_reversal_comparison as paired
from phase4_reversal_comparison import DATA,HOME,sha,read,check

PIN = '002a23aceeab2be27c3b2f1091742967264dd373db0d0df5b8c0dbfc567c4a97'
LABELS = ('0.5 mm 导轨','0.1 mm 导轨','1.5 mm 导轨','无导轨')
TITLES = ('先内收 0.20 mm','先外移 0.20 mm')
STATES = {'quiet':'正常','unresolved':'不确定','inward':'收窄','outward':'张开'}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#153534;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1070px;margin:auto;padding:36px 24px}small{font:bold 12px monospace;letter-spacing:2px;color:#267167}
h1{font-size:clamp(25px,4vw,36px);line-height:1.35;margin:10px 0}p{margin:10px 0 18px;color:#46605e}
section{border:1px solid #dae4df;background:white;padding:22px;margin:18px 0;border-radius:14px}
svg{width:100%;display:block;font:15px "Microsoft YaHei",sans-serif;fill:#153534}svg text{font-variant-numeric:tabular-nums}
input{position:absolute;opacity:0}label{display:inline-block;border-radius:6px;cursor:pointer;padding:8px 14px;background:#e0eae6;margin:3px}
input:checked+label{background:#125d55;color:#fff}input:focus-visible+label{outline:3px solid #b84919}
h2{margin:0;font-size:19px}.panel{display:none}.readings{display:grid;grid-template-columns:1fr 1fr;gap:18px}
article{padding:14px 18px;border:1px solid #d6e0de;border-radius:10px}strong{display:block;color:#17695e;font-size:20px}
article+article strong{color:#a84b1d}span{font-size:14px;color:#506866}
footer{font-size:14px;color:#48615d} hr{border:0;margin:5px}b{color:#153534}
@media(max-width:700px){.readings{grid-template-columns:1fr}section{padding:12px}main{padding:20px 10px}}
"""


def chart(a,b,t):
    def pos(mm):
        return 190+mm*4500
    line = pos(.12)
    out = [f'<svg role="img" aria-label="第 {t} 步视觉与材料变化，单位毫米" viewBox="0 0 960 298">',
           f'<rect x="{line}" y="44" width="135" height="217" rx="5" fill="#fdf0e4"/>',
           f'<text x="{line}" y="23" text-anchor="middle" fill="#9f4615">原界限 0.120 mm</text>']
    for i in range(6):
        mm = i*.03
        x = pos(mm)
        color = '#b44d17' if i==4 else '#d4dfdc'
        out.append(f'<path d="M{x} 35 V263" stroke="{color}" stroke-dasharray="4 3"/>'
                   f'<text x="{x}" y="286" text-anchor="middle">{mm:.2f}</text>')
    for j,(item,title) in enumerate(zip((a,b),TITLES,strict=True)):
        y = 87+113*j
        out.append(f'<text x="8" y="{y-20}" font-weight="bold">{title}</text>')
        for i,(tag,v) in enumerate([('视觉估计',item['estimate']['jaw_texture']),('材料复算',item['mm'])]):
            c = '#647887' if not i else '#147464' if v<=.12 else '#b04c17'
            yy = y-9+i*36
            x = pos(v)
            out.append(f'<text x="168" y="{yy+5}" text-anchor="end">{tag}</text>'
                       f'<path d="M190 {yy} H{x}" stroke="{c}" stroke-width="5"/>'
                       f'<circle cx="{x}" cy="{yy}" r="6" fill="{c}"/>'
                       f'<text x="{x+13}" y="{yy+5}" fill="{c}">{v:.4f}</text>')
    return ''.join(out)+'</svg>'


def panel(item,t):
    arms = [next(f for f in p['readings'] if f['tick']==t) for p in item['paths'].values()]
    a,b = arms
    gap = abs(a['mm']-b['mm'])
    delta = abs(a['estimate']['jaw_texture']-b['estimate']['jaw_texture'])
    cards = []
    for title,x in zip(TITLES,arms,strict=True):
        reading = x['repeat'] or x['fresh']
        z = reading['bounds']
        note = f'按来向估计的区间为 {z[0]:.4f} 至 {z[1]:.4f} mm' if z else '来向条件不成立，保留原来的不确定判断'
        cards.append(f'<article>{title}<strong>视觉复核 · {STATES[x["label"]]}</strong>'
                     f'<span>{note}<br>独立复算 · {STATES[x["truth"]]}，{x["mm"]:.4f} mm</span></article>')
    return (f'<h2>两次实验的视觉估计相差 {delta:.4f} mm，材料实际收窄量相差 {gap:.4f} mm</h2>'
            +chart(a,b,t)+'<div class="readings">'+''.join(cards)+'</div>')


def render(rows):
    cfg = paired.summarize(rows)
    check(cfg['useful'] and cfg['contrasts']==8 and cfg['false_new']==0,'wrong paired experiment')
    inputs,sections,selectors = [],[],[]
    for i,(row,title) in enumerate(zip(rows.values(),LABELS,strict=True)):
        inputs.append(f'<input id="s{i}" type="radio" name="slot" {"checked" if i==0 else ""}>'
                      f'<label for="s{i}">{escape(title)}</label>')
        for t in paired.TIMES:
            selectors.append(f'#s{i}:checked~#t{t}:checked~.s{i}t{t}')
            sections.append(f'<section class="panel s{i}t{t}">'+panel(row,t)+'</section>')
    inputs.append('<hr>')
    for t in paired.TIMES:
        inputs.append(f'<input id="t{t}" type="radio" name="tick" {"checked" if t==382 else ""}>'
                      f'<label for="t{t}">第 {t} 步 · {"到位" if t==382 else "静止复拍"}</label>')
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>相同钳位下的材料变化</title><style>'+CSS+','.join(selectors)+'{display:block}</style>'
            '<main><small>PHASE 4.7 / PAIRED SIMULATION</small><h1>右钳回到相同位置，试片收窄量不同</h1>'
            '<p>第二刀后，右钳从两个方向到达内收 0.10 mm 的位置。切换导轨与采样时刻，查看光学估计和封存后的材料复算。</p>'
            +''.join(inputs)+''.join(sections)+
            '<footer><b>8 次正常均通过复核，8 次越界均保持不确定。</b>原始区间对全部 16 次都不确定。'
            '若仅凭三项光学点估计一致便判正常，会误判全部 8 次越界。<br>'
            '四对轨迹共享三个初始机械状态。每对在相隔 50 ms 的两个时刻观察。正值代表相对第二刀停靠时收窄。'
            '材料复算只用于独立评分。试验期间剪刀保持闭合，没有新切割或释放。</footer></main></html>')


def main():
    folder = HOME/paired.ID
    summary = read(folder/'summary.json')
    rows = read(folder/'scores.json')
    check(sha(folder/'summary.json')==PIN==sha(DATA/paired.ID/'summary.json')
          and summary==dict(paired.summarize(rows),start=sha(folder/'start.json'),scores=sha(folder/'scores.json'))
          and summary['scores']==sha(DATA/paired.ID/'scores.json'),'changed paired records')
    html = render(rows)
    dest = DATA/(paired.ID+'_viewer')
    dest.mkdir(exist_ok=False)
    page = dest/'index.html'
    page.write_text(html,encoding='utf8',newline='\n')
    check(page.read_text(encoding='utf8')==html and html.count('<svg ')==8,'incomplete rendering')
    print(page,sha(page))


if __name__=='__main__':
    main()
