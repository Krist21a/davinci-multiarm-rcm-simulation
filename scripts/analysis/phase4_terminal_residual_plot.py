"""Plot the sealed transect table, without consuming RGB images or issuing any action."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

PIN = '4f2b8c579ddbe7e84c0dff018f674b7aa3820148974909abade161d3e3e2a155'
GROUP = 'phase4_visual_chain_v10'
KEYS = ('near','middle','terminal','beyond')
TAGS = ('third_post','fourth_post','fourth_park')


def read(folder,key,pin):
    data = (folder/(key+'.json')).read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError('different experiment')
    return json.loads(data)


def plot(folder,fonts):
    summary = read(folder,'summary',PIN)
    lock = read(folder,'lock',summary['lock'])
    observations = read(folder,'predictions',lock['predictions'])[GROUP]
    scores = read(folder,'scores',summary['scores'])[GROUP]
    ink,muted,teal,pale,gold = '#112D3D','#496578','#007E78','#DBE4E8','#AB4A18'
    sheet = Image.new('RGB',(1640,1000),'#FCFDFD')
    pen = ImageDraw.Draw(sheet)
    def label(x,y,txt,size=26,colour=ink,bold=False,align='lm'):
        face = 'msyhbd.ttc' if bold else 'msyh.ttc'
        font = ImageFont.truetype(str(fonts/face),size)
        pen.text((x,y),txt,font=font,anchor=align,fill=colour)
    label(70,62,'末刀后，切口张开能否证明连接已全部切断？',46,ink,True)
    label(72,135,'两条无标记仿真轨迹  /  每段 7 条截线  /  断边数由封存后的仿真记录核验',25,muted)
    for i,(title,x) in enumerate((('观察时刻',72),('已断连接',371),('近段',619),('中段',869),
                                 ('末段',1119),('前方对照',1369))):
        label(x,218,title,26,muted,True,'lm' if i==0 else 'mm')
    for idx,slot in enumerate(('probe_0_0','probe_1_0')):
        rows = observations[slot]['raw']
        record = scores[slot]
        top = 263+idx*290
        final = record['fourth_post']['edges']['newly_dead_edges']
        gap = record['fourth_post']['result']['median']
        accent = gold if final<18 else teal
        pen.rounded_rectangle((58,top,1578,top+60),radius=8,fill='#FDF1E9' if final<18 else '#E5F4F1')
        label(79,top+29,'轨迹 '+('A' if idx==0 else 'B')+'    '+('剩余 1 条连接' if final<18 else '18 条全部切断'),
              27,accent,True)
        observed = record['fourth_post']['bands']['terminal']['n']
        label(1550,top+29,f'末刀返回时中段张开 {gap:.2f} mm     末段可见 {observed}/7',26,accent,True,'rm')
        for j,(tag,title) in enumerate(zip(TAGS,('第三刀返回','第四刀返回','第四刀停靠'),strict=True)):
            y = top+103+j*62
            reference = 'third_park' if tag=='third_post' else tag
            count = record[reference]['edges']['newly_dead_edges']
            label(79,y,title)
            label(371,y,f'{count}/18',27,ink,True,'mm')
            for col,key in enumerate(KEYS):
                evidence = rows[tag]['reading']['bands'][key]
                series = evidence['rows']
                if len(series)!=7 or sum(bool(v) for v in series)!=evidence['summary']['n']:
                    raise ValueError('changed observation')
                for k,v in enumerate(series):
                    x = 619+250*col+(k-3)*29
                    pen.rounded_rectangle((x-11,y-15,x+11,y+15),radius=4,fill=teal if v else pale)
    pen.line((65,845,1575,845),fill=pale,width=2)
    for x,colour,caption in ((78,teal,'看清两侧边界和更深的背景'),(596,pale,'未取得有效开口读数，不能据此认定仍有连接')):
        pen.rounded_rectangle((x,881,x+24,909),radius=4,fill=colour)
        label(x+40,895,caption,25,muted)
    label(77,955,'连续切割第 10 版  ·  A 与 B 的初始状态不同。旧批次只有一条 17/18 轨迹，不能据此估算检出率。',23,muted)
    return sheet


if __name__=='__main__':
    import os
    import sys
    if len(sys.argv)!=2:
        raise SystemExit('Pass the experiment root containing phase4_terminal_residual_v1')
    root = Path(sys.argv[1])
    image = plot(root/'phase4_terminal_residual_v1',Path(os.environ['WINDIR'])/'Fonts')
    output = root/'phase4_terminal_residual_figure_v1'
    output.mkdir(exist_ok=True)
    with (output/'transects.png').open('xb') as dest:
        image.save(dest,format='PNG')
    print(output/'transects.png')
