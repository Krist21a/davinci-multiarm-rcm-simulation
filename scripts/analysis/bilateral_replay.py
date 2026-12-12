"""Build an offline step viewer directly from verified CoppeliaSim observations."""
import base64
import hashlib
import json
from pathlib import Path

from PIL import Image

TEMPLATE = Path(__file__).with_name('bilateral_replay.html')
ARMS = ('psm1', 'psm3')


def frame_data(folder, row):
    path = folder/'result.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['result_sha256'] or not row['released']:
        raise ValueError('unverified replay')
    data = json.loads(path.read_bytes())
    checkpoints = data['checkpoints']
    records = data['monitor']
    frames = []

    def add(label, files, frame, phase):
        photos = []
        for name, view in files:
            path = folder/(name+'.png')
            with Image.open(path) as img:
                if img.format != 'PNG' or img.size not in ((1200, 840), (960, 720)):
                    raise ValueError('invalid simulator image')
                img.verify()
            binary = path.read_bytes()
            photos.append(dict(label=view, file=path.name, sha256=hashlib.sha256(binary).hexdigest(),
                               src='data:image/png;base64,'+base64.b64encode(binary).decode('ascii')))
        counts = frame.get('counts')
        if counts is None:
            counts = {a: len(frame['contacts'][a]) for a in ARMS}
        frames.append(dict(label=label, section=phase, seconds=round(frame.get('time_s', frame.get('t')), 2),
                           cuts=frame['closures'], contacts=[counts[a] for a in ARMS], photos=photos))

    def overview(label, name, frame, phase):
        add(label, [(name, '正面'), (name+'_reverse', '背面')], frame, phase)

    def detail(name):
        return [(f'{arm}_{name}_{angle}', f'{arm.upper()} {label}')
                for angle, label in [('side', '侧面'), ('edge', '片边'), ('reverse', '对侧')] for arm in ARMS]

    overview('双钳完成预载', '01_loaded', checkpoints['loaded'], '牵拉')
    active = [i for i, f in enumerate(records) if f['stage'] == 'active']
    for j, goal in enumerate(data['multipoint']['aims']):
        n = goal['row']
        title = '第'+str(j+1)+'剪'
        overview(title+'前对准', f'{2*j+2:02d}_before_{n}', records[goal['closure_frame']], title)
        end = max(i for i, s in enumerate(data['tracking']) if s['phase'] == f'review_{n}')
        overview(title+'后复查', f'{2*j+3:02d}_after_{n}', records[active[end]], title)
        if j == 1 and data['events']:
            event = data['events'][0]
            last = max(i for i, f in enumerate(records) if f['stage'] == 'withdraw')
            for name, label, index in [('alarm', 'PSM1 检出滑移', event['start']),
                                       ('withdrawn', 'PSM1 卸载退出', last),
                                       ('recovered', 'PSM1 重新夹持', event['end'])]:
                add(label, detail(name), records[index], '重抓')
    add('剪刀回位 · 双钳仍夹持', [('10_ready', '正面'), ('10_ready_reverse', '背面')]+detail('after_cut'),
        checkpoints['ready'], '回位')
    overview('双钳松开并退出', '11_clear', checkpoints['release_4'], '释放')
    if (any(a['seconds'] > b['seconds'] for a, b in zip(frames, frames[1:]))
            or frames[-1]['contacts'] != [0, 0] or frames[-1]['cuts'] != 4):
        raise ValueError('inconsistent sequence')
    return dict(name=row['name'], frames=frames, offset=row['offset_v_mm'], source=row['result_sha256'],
                transport=[row['transfer_mm'][a] for a in ARMS],
                deep=[min(row['pre'][a]['min_deep'], row['hold'][a]['min_deep']) for a in ARMS],
                peak=row['fourth']['peak_mm'], tip=row['fourth']['tip_error_mm'])


def render(root, report):
    if not report['evidence_verified'] or not report['target_met']:
        raise ValueError('no qualifying run')
    cases = [frame_data(root/r['name'], r) for r in report['cases']]
    content = json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    html = TEMPLATE.read_text(encoding='utf-8').replace('<!--RUN_DATA-->', content)
    images = {c['name']: {p['file']: p['sha256'] for f in c['frames'] for p in f['photos']} for c in cases}
    return html, dict(sha256=hashlib.sha256(html.encode('utf-8')).hexdigest(), images=images)
