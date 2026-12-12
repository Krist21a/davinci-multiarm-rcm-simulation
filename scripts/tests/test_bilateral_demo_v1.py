"""Local launcher and offline replay of the three-arm milestone."""
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/task'), str(ROOT/'scripts/analysis')]
import project
import bilateral_replay as replay
import run_bilateral_demo_v2 as demo


class DemoEntry(unittest.TestCase):
    def test_only_field_permutations_are_representation_changes(self):
        events = [dict(t=4., constraints=6, from_angle=.5, to_angle=0, arm='psm2'),
                  dict(t=6., constraints=4, from_angle=.5, to_angle=0, arm='psm2')]
        fields = list(events[0])

        def hashes(items):
            d = dict(moves=[], decisions=[], events=[], tissue=dict(cut_events=items))
            return demo.command_hashes(d, fields)

        original, reference = hashes(events)
        raw, revised = hashes([dict(reversed(list(e.items()))) for e in events])
        self.assertNotEqual(raw, original)
        self.assertEqual(original, reference)
        self.assertEqual(revised, reference)
        self.assertNotEqual(hashes(events[::-1])[1], reference)
        self.assertNotEqual(hashes([dict(events[0], t=4.000000000000001), events[1]])[1], reference)
        for item in [dict(events[0], extra=1), dict(t=4.)]:
            with self.assertRaises(ValueError):
                hashes([item])

    def test_motion_comparison_is_complete_and_paired(self):
        audit = demo.audit
        batch = demo.motion.manifest()
        reference = {r['name']: r for r in audit.read(demo.motion.motion.RESULT)['cases']}
        saved = audit.read(demo.motion.RESULT)
        rows = saved['cases']
        self.assertEqual(saved['batch_sha256'], demo.parent.digest(batch))
        self.assertEqual(saved['verifier_sha256'], audit.sha(Path(audit.__file__)))
        for k, v in audit.summarize(rows, batch, reference).items():
            self.assertEqual(v, saved[k])
        self.assertEqual((saved['qualified'], saved['controls'], saved['lost']), (16, 4, []))
        self.assertEqual(set(saved['refreshed']), {'trial_e_minus', 'near_e_minus', 'fresh_i_minus'})
        for change in (dict(paired_steps=373), dict(unchanged_commands=False), dict(replicated=False)):
            with self.assertRaises(ValueError):
                audit.summarize([dict(rows[0], **change)]+rows[1:], batch, reference)

    def test_milestone_requires_every_repeated_command_and_support_trace(self):
        report = demo.base.load(demo.RESULT)
        batch = demo.manifest('milestone')
        rows = report['cases']
        self.assertEqual(report['batch_sha256'], demo.parent.digest(batch))
        totals = demo.first.summarize(rows, batch)
        self.assertTrue(totals['milestone_verified'])
        for k, v in totals.items():
            self.assertEqual(report[k], v)
        for p, length in [('nominal', 1), ('recovery', 2)]:
            result = demo.first.summarize(rows[:length], demo.manifest(p))
            self.assertTrue(result['target_met'])
            self.assertFalse(result['milestone_verified'])
        for changed in [rows[:-1], rows[::-1], rows[:1]*8]:
            with self.assertRaises(ValueError):
                demo.first.summarize(changed, batch)
        for k in ['support_sha256', 'centre_sha256', 'command_sha256']:
            bad = [dict(rows[0], **{k: '0'*64})]+rows[1:]
            self.assertFalse(demo.first.summarize(bad, batch)['target_met'])
        images = report['viewer']['images']
        self.assertEqual(list(images), list(batch['cases']))
        for r in rows:
            self.assertEqual(len(images[r['name']]), 28 if r['fault'] == 'nominal' else 46)

    def test_demo_passes_only_the_selected_profile_and_exit_code(self):
        with patch.object(project, 'child_environment', return_value={}) as config, patch.object(
                project.subprocess, 'run') as run:
            run.return_value.returncode = 9
            argv = ['demo', '--profile', 'recovery', '--out', 'a folder', '--workers', '2']
            self.assertEqual(project.main(argv), 9)
            config.assert_called_once_with('sim-python')
            cmd = run.call_args.args[0]
            self.assertEqual(Path(cmd[2]), ROOT/'scripts/task/run_bilateral_demo_v2.py')
            self.assertEqual(cmd[3:], argv[1:])
            self.assertEqual(project.main(argv+['--verify-only']), 9)
            self.assertEqual(run.call_args.args[0][-1], '--verify-only')
            config.assert_called_with('demo')

    @staticmethod
    def nominal():
        def checkpoint(t, closures, engaged=True):
            return dict(t=t, counts=dict(psm1=9, psm3=11) if engaged else dict(psm1=0, psm3=0),
                        closures=closures)
        checkpoints = dict(loaded=checkpoint(5, 0), ready=checkpoint(15, 4), release_4=checkpoint(16, 4, False))
        shots = ['01_loaded', '10_ready', '11_clear']
        monitor, tracking, goals = [], [], []
        for j, row in enumerate((3, 5, 7, 9)):
            shots += [f'{2*j+2:02d}_before_{row}', f'{2*j+3:02d}_after_{row}']
            goals.append(dict(row=row, closure_frame=2*j))
            tracking.extend([dict(phase=f'advance_{row}'), dict(phase=f'review_{row}')])
            for tick in (0, 1):
                monitor.append(dict(stage='active', time_s=6+2*j+tick, closures=j+tick,
                                    contacts=dict(psm1=[1, 2], psm3=[3, 4, 5])))
        return shots, dict(checkpoints=checkpoints, monitor=monitor, tracking=tracking, events=[],
                           multipoint=dict(aims=goals))

    def test_capture_order_and_both_sides_of_every_step(self):
        shots, data = self.nominal()
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root/'nominal'
            folder.mkdir()
            path = folder/'result.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            stream = io.BytesIO()
            Image.new('RGB', (1200, 840)).save(stream, 'PNG')
            image = stream.getvalue()
            for stem in shots:
                for suffix in ('.png', '_reverse.png'):
                    (folder/(stem+suffix)).write_bytes(image)
            for arm in ('psm1', 'psm3'):
                for angle in ('side', 'edge', 'reverse'):
                    (folder/f'{arm}_after_cut_{angle}.png').write_bytes(image)
            support = dict(psm1=dict(min_deep=2), psm3=dict(min_deep=3))
            row = dict(name='nominal', released=True, result_sha256=sha256(path.read_bytes()).hexdigest(),
                       pre=support, hold=support, fourth=dict(peak_mm=.02, tip_error_mm=.03),
                       offset_v_mm=None, transfer_mm=dict(psm1=.19, psm3=.18))
            report = dict(evidence_verified=True, target_met=True, cases=[row])
            html, receipt = replay.render(root, report)
            self.assertEqual(receipt['sha256'], sha256(html.encode()).hexdigest())
            self.assertEqual(len(receipt['images']['nominal']), 28)
            content = html.split('id="records">')[1].split('</script>')[0]
            frames = json.loads(content)[0]['frames']
            self.assertEqual([x['cuts'] for x in frames], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4])
            self.assertEqual(frames[-1]['contacts'], [0, 0])
            for i, f in enumerate(frames):
                self.assertEqual(len(f['photos']), 8 if i == len(frames)-2 else 2)
                for p in f['photos']:
                    self.assertEqual(base64.b64decode(p['src'].split(',')[1]), image)
            with self.assertRaises(ValueError):
                replay.render(root, dict(report, target_met=False))
            path.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                replay.render(root, report)


if __name__ == '__main__':
    unittest.main()
