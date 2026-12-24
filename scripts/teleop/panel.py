"""Tk runs on the main thread. Only frames and input snapshots cross the thread boundary."""
import time
import tkinter as tk
from PIL import Image, ImageTk

from controls import key_name

BG = '#09121c'
SURFACE = '#101e2b'
EDGE = '#253747'
TEXT = '#ebf4fc'
SUB = '#9cb1c2'
MINT = '#62e0c0'
BLUE = '#85c5ff'
GOLD = '#ffcb81'
RED = '#ff8c86'
W, H = 1220, 840


def guide(f):
    if f.fault:
        return f.fault, RED
    if f.cut_mm >= f.target_mm:
        if f.counts.get('psm1'):
            return '达到目标长度，按 F 松开左钳', MINT
        if f.counts.get('psm3'):
            return '按 3 让辅助钳松开并撤回', MINT
        return '练习结束，暂停后按 F5 再练一次', MINT
    if f.wrist:
        return '腕部模式  ·  按 Tab 切回平移', GOLD
    if not f.counts.get('psm1'):
        return ('按 F 夹住左侧片边' if f.opened['psm1'] else '左钳未夹稳，按 F 张开后重新定位'), BLUE
    if not f.counts.get('psm3'):
        return '按 2 自动牵拉，或按 1 让辅助钳夹持', GOLD
    if f.strain < f.low:
        return '等待补拉，或点按 R 增加左侧牵拉', GOLD
    if not f.opened['psm2']:
        return '按 H 打开剪刀，再沿器械轴进给', BLUE
    if f.lateral > 1.5:
        return '剪尖偏离中线，用 I J K L 微调', GOLD
    if f.target_mm - f.cut_mm <= 1.01:
        if f.offset < .45:
            return '最后一格，按 Shift + O 精细进给', GOLD
        if f.offset > .75:
            return '最后一格，按 Shift + U 微退', GOLD
        return '最后一格，按 H 合剪并核对读数', MINT
    if f.offset < 1.65:
        return '按住 O 进给，观察剪尖与切口前缘', MINT
    if f.offset > 2.5 or f.offset + f.cut_mm > f.target_mm + .15:
        return '按 U 回退，减少剪尖超前量', GOLD
    return '点按 H 合剪，查看连续切口读数', MINT


class Panel:
    def __init__(self, root, keys, close):
        self.root, self.keys, self.close = root, keys, close
        root.title('Scope  ·  四臂内窥镜仿真')
        ratio = min(1.12, (root.winfo_screenwidth()-36)/W, (root.winfo_screenheight()-92)/H)
        root.geometry(f'{int(W*ratio)}x{int(H*ratio)}')
        root.minsize(854, 588)
        root.configure(bg=BG)
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.frame = None
        self.error = ''
        self.status = '正在启动独立仿真实例'
        self.paused = True
        self.buttons = []
        self.overlay = True
        self.v_down = False
        self.dirty = True
        self.started = time.monotonic()
        self.message, self.until = '', 0
        self.photo = self.cache = None
        root.bind('<KeyPress>', self.press)
        root.bind('<KeyRelease>', self.release)
        root.bind('<FocusOut>', self.blur)
        root.bind('<Configure>', self.resize)
        root.protocol('WM_DELETE_WINDOW', close)
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<Motion>', self.hover)
        self.canvas.focus_set()

    def resize(self, event):
        self.dirty = True

    def press(self, e):
        k = key_name(e.keycode)
        if k == 'v':
            if not self.v_down:
                self.overlay = not self.overlay
            self.v_down = True
        elif k == 'escape' or not (e.state & (0x0004 | 0x20000)):
            self.keys.press(k)
        self.dirty = True
        if k == 'tab':
            return 'break'

    def blur(self, event):
        self.v_down = False
        self.keys.blur()

    def release(self, event):
        key = key_name(event.keycode)
        if key == 'v':
            self.v_down = False
        self.keys.release(key)

    def button_at(self, event):
        for x, y, w, h, k in self.buttons:
            if x <= event.x <= x+w and y <= event.y <= y+h:
                return k
        return None

    def click(self, event):
        self.canvas.focus_set()
        k = self.button_at(event)
        if k == 'v':
            self.overlay = not self.overlay
            self.dirty = True
        elif k:
            self.keys.press(k)
            self.keys.release(k)
            self.dirty = True

    def hover(self, event):
        self.canvas.configure(cursor='hand2' if self.button_at(event) else '')

    def accept(self, frame):
        self.frame = frame
        if frame.message:
            self.message, self.until = frame.message, time.monotonic() + 1.8
        self.dirty = True

    def xy(self, x, y):
        return round(self.x0 + x*self.s), round(self.y0 + y*self.s)

    def rect(self, x, y, w, h, color, border=''):
        self.canvas.create_rectangle(*self.xy(x,y), *self.xy(x+w,y+h), fill=color, outline=border)

    def line(self, x, y, x2, y2, color=EDGE, width=1):
        self.canvas.create_line(*self.xy(x,y), *self.xy(x2,y2), fill=color, width=width)

    def ring(self, x, y, r, color, width=1, fill=''):
        self.canvas.create_oval(*self.xy(x-r,y-r), *self.xy(x+r,y+r), outline=color,
                                fill=fill, width=width)

    def text(self, x, y, value, size=15, color=TEXT, bold=False, anchor='w', mono=False, wrap=0):
        family = 'Consolas' if mono else 'Microsoft YaHei UI'
        font = (family, -round(size*self.s), 'bold' if bold else 'normal')
        self.canvas.create_text(*self.xy(x,y), text=value, fill=color, anchor=anchor, font=font,
                                width=int(wrap*self.s), justify='center' if anchor=='center' else 'left')

    def button(self, x, y, width, k, label, active=False, height=36):
        self.rect(x,y,width,height, '#18423f' if active else '#182b3b', MINT if active else EDGE)
        self.text(x+width/2,y+height/2,label,15,MINT if active else TEXT,True,'center')
        self.buttons.append((*self.xy(x,y), width*self.s, height*self.s, k))

    def draw(self):
        c = self.canvas
        self.s = min(c.winfo_width()/W, c.winfo_height()/H)
        if self.s < .2:
            return
        self.x0, self.y0 = (c.winfo_width()-W*self.s)/2, (c.winfo_height()-H*self.s)/2
        self.buttons = []
        c.delete('all')
        self.dirty = False
        f = self.frame
        self.ring(42,36,14,MINT,2)
        self.ring(42,36,6,MINT,2)
        self.line(42,17,42,26,MINT,2)
        self.line(42,46,42,55,MINT,2)
        self.text(73,35,'SCOPE',26,TEXT,True,mono=True)
        self.line(168,23,168,49)
        self.text(191,35,'双手遥操作',21,TEXT,True)
        self.text(335,36,'三器械臂   /   内窥镜臂',14,SUB)
        if not f or self.error:
            self.rect(24,74,1172,729,SURFACE,EDGE)
            self.text(610,314,'四臂仿真工作台',30,TEXT,True,'center')
            self.text(610,385,self.error[:340] or self.status,17,RED if self.error else MINT,
                      False,'center',wrap=980)
            if not self.error:
                self.text(610,465,f'{int(time.monotonic()-self.started)} s    ·    就绪后按空格开始',
                          16,SUB,False,'center')
            self.text(610,677,'左手  WASD  移动  /  F  夹持       右手  IJKL  移动  /  H  开合剪刀',
                      16,TEXT,False,'center')
            return
        state = '已锁定' if f.fault else '已暂停' if self.paused else '操作中'
        color = RED if f.fault else GOLD if self.paused else MINT
        self.ring(771,36,4,color,fill=color)
        self.text(786,35,state,16,color,True)
        if f.fault:
            self.button(874,17,176,'f5','F5   重置场景',True)
        else:
            self.button(874,17,176,'space','空格   继续' if self.paused else '空格   暂停',self.paused)
        if self.paused and not f.fault:
            self.button(1064,17,132,'f5','F5   重置')
        else:
            self.button(1064,17,132,'v','V   标注',self.overlay)
        self.view(f)
        self.sidebar(f)
        self.hands(f)
        self.text(26,817,'Tab   切换平移 / 腕部      ·      Shift   精调      ·      V   标注      ·      窗口失焦自动暂停',14,SUB)
        self.text(1196,817,'模型真值辅助    /    非临床仿真',14,SUB,anchor='e')

    def view(self, f):
        x,y,w,h = 24,74,768,576
        pixels = (round(w*self.s), round(h*self.s))
        if self.cache is not f.image or (self.photo.width(), self.photo.height()) != pixels:
            self.photo = ImageTk.PhotoImage(f.image.resize(pixels,Image.Resampling.BILINEAR))
            self.cache = f.image
        self.canvas.create_image(*self.xy(x,y), image=self.photo, anchor='nw')
        self.rect(x+14,y+14,194,32,'#0d1a24')
        self.text(x+25,y+30,f'ECM   /   {f.fov}°    {f.camera}',14,MINT,True)
        if self.overlay:
            # Screen annotations are projections of model coordinates, including occluded tips.
            for key, label, color, dx, dy in [('psm1','L',BLUE,-30,-26),('psm2','R',MINT,30,-30),
                                               ('psm3','A',GOLD,29,26)]:
                pos = f.points[key]
                if pos and 42 < pos[0] < 598 and 42 < pos[1] < 438:
                    u,v = x+1.2*pos[0],y+1.2*pos[1]
                    self.line(u,v,u+dx,v+dy,color)
                    self.ring(u,v,4,color,2)
                    self.ring(u+dx,v+dy,12,color,1,BG)
                    self.text(u+dx,v+dy,label,15,color,True,'center',True)
            for key,col in (('front',TEXT), ('end',GOLD)):
                p = f.points[key]
                if p and 10 < p[0] < 630 and 10 < p[1] < 470:
                    u, v = x+1.2*p[0], y+1.2*p[1]
                    self.line(u-6,v,u+6,v,col,2)
                    self.line(u,v-6,u,v+6,col,2)
            self.rect(x+14,y+h-45,202,31,'#0d1a24')
            self.text(x+25,y+h-30,'+  切口前缘',14,TEXT)
            self.text(x+124,y+h-30,'+  终点',14,GOLD)
        if self.paused or f.fault:
            self.rect(x+w-310,y+h-53,296,39,'#0a1622')
            self.text(x+w-162,y+h-34,'已停止   ·   F5 重置' if f.fault else '按空格开始或继续',
                      17,RED if f.fault else GOLD,True,'center')

    def sidebar(self, f):
        x = 810
        self.rect(x,74,386,576,SURFACE,EDGE)
        self.text(832,102,'薄片剪切练习',19,TEXT,True)
        self.text(1173,102,'仿真读数',14,SUB,anchor='e')
        self.text(832,150,f'{f.cut_mm:.1f}',36,MINT,True,mono=True)
        self.text(929,154,f'/  {f.target_mm:.0f} mm   连续切口',15,SUB)
        self.text(1173,154,f'撕裂 {f.torn}',14,RED if f.torn else SUB,anchor='e')
        self.rect(833,179,339,5,EDGE)
        self.rect(833,179,339*min(1, f.cut_mm/f.target_mm),5,MINT)
        for i,(label,value) in enumerate([('中心应变', f'{f.strain:.1%}'), ('剪尖超前',f'{f.offset:+.1f} mm'),
                                          ('侧向偏差',f'{f.lateral:.1f} mm')]):
            xx = 833+119*i
            self.text(xx,209,label,14,SUB)
            self.text(xx,235,value,18,TEXT,True,mono=True)
        tip, color = guide(f)
        self.rect(828,259,350,46,'#0c1925')
        self.rect(828,259,3,46,color)
        self.text(843,282,tip,15,color,True,wrap=323)
        self.line(831,322,1175,322)
        self.text(832,350,'辅助钳',17,GOLD,True)
        self.text(908,350,'PSM3',14,SUB,True,mono=True)
        self.text(1174,350,f.assist,15,TEXT,True,'e')
        self.button(832,378,164,'1','1    夹持右缘')
        self.button(1008,378,164,'2','2    自动牵拉','自动' in f.assist or '补拉 · 余' in f.assist)
        self.button(832,425,164,'3','3    松开撤回')
        self.button(1008,425,164,'0','0    停止辅助')
        self.line(831,482,1175,482)
        self.text(832,511,'内窥镜',17,MINT,True)
        self.text(908,511,'ECM',14,SUB,True,mono=True)
        self.text(1174,511,'方向键  手动调镜',14,SUB,anchor='e')
        self.button(832,539,164,'4','4    跟随双手',f.camera=='跟随双手')
        self.button(1008,539,164,'5','5    跟随剪刀',f.camera=='跟随剪刀')
        self.button(832,586,164,'6','6    回中定镜')
        self.button(1008,586,164,'c','C    切换视野')

    def hands(self, f):
        for x,arm,name,position,letters,depth,toggle,color in (
            (24,'psm1','左手   ·   牵拉钳','PSM1','W A S D','Q / E','F',BLUE),
            (619,'psm2','右手   ·   剪刀','PSM2','I J K L','U / O','H',MINT)):
            self.rect(x,667,577,124,SURFACE,EDGE)
            self.text(x+21,695,name,18,color,True)
            self.text(x+179,695,position,15,SUB,True,mono=True)
            state = '张开' if f.opened[arm] else '闭合'
            if f.counts.get(arm):
                state = f'夹持 {f.counts[arm]} 点'
            self.text(x+555,695,state,15,TEXT,True,'e')
            self.line(x+21,714,x+556,714)
            for dx,key,what in [(21, letters, '偏航 / 俯仰' if f.wrist else '画面移动'),
                                (220,depth,'滚转' if f.wrist else '后退 / 前进'),
                                (407,toggle,'开合钳口' if arm=='psm1' else '开合剪刀')]:
                self.text(x+dx,738,key,17,color,True,mono=True)
                self.text(x+dx,764,what,14,TEXT)
        if not f.wrist:
            self.text(409,695,'R / T   外拉 / 回送',14,SUB,anchor='center')
        else:
            self.text(409,695,'腕部模式',14,GOLD,True,'center')
        if self.message and self.until > time.monotonic() and not self.paused:
            self.rect(245,87,325,37,'#0d1a24')
            self.text(408,105,self.message,14,TEXT,True,'center')
