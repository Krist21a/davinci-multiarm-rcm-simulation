"""The native camera must reject every stale packet and preserve both sensor arrays."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_pixel_pipe as bench
from run_phase4_pixel_pipe import pipe,read,sha


class Transport(unittest.TestCase):
    def test_required_sequence_and_binary_lengths(self):
        candidate = [b'abc/1/3/2',bytes(18),bytes(24)]
        self.assertEqual(pipe.unpack(candidate,'abc',1,3,2),tuple(candidate[1:]))
        for item in (candidate[:2],candidate+[b''],[b'xxx/1/3/2',*candidate[1:]],
                     [b'abc/2/3/2',*candidate[1:]],[b'abc/1/2/3',*candidate[1:]],
                     [candidate[0],bytes(17),bytes(24)],[*candidate[:2],bytes(25)]):
            with self.assertRaises(ValueError):
                pipe.unpack(item,'abc',1,3,2)

    def test_failures_latch(self):
        for issue in ('good','late','changed','mismatch','extra','missing','stamp'):
            with self.subTest(issue=issue):
                sim = SimpleNamespace(callScriptFunction=Mock(return_value=(1.+int(issue=='stamp'),
                                                                           1+int(issue=='mismatch'))),
                                      getSimulationTime=lambda:1.+int(issue=='changed'))
                data = [b'abc/1/3/2',bytes(18),bytes(24)]
                pull = SimpleNamespace(poll=Mock(side_effect=[issue!='late',issue=='extra']),
                                       recv_multipart=lambda:data[:-1] if issue=='missing' else data)
                stream = pipe.Receiver(sim,0,pull)
                with patch.object(pipe.secrets,'token_hex',return_value='abc'):
                    if issue == 'good':
                        self.assertEqual(stream.fetch(2,1.,3,2),tuple(data[1:]))
                        self.assertFalse(stream.failed)
                    else:
                        for _ in range(2):
                            with self.assertRaises(ValueError):
                                stream.fetch(2,1.,3,2)
                self.assertEqual(sim.callScriptFunction.call_count,1)

    def test_each_role_must_be_faster_and_complete(self):
        rows = []
        for j in range(20):
            i = j//2
            rows.append(dict(role=('work','review')[j%2],index=i,sequence=j+1,seed=4149560+j,
                             depth_range_m=.1,order=list(bench.METHODS[::1 if i%2 == 0 else -1]),
                             ns=dict(render=30,ordinary=20,pipe=10),
                             native=dict.fromkeys(bench.METHODS,f'{2*j:064x}'),
                             noisy=dict.fromkeys(bench.METHODS,f'{2*j+1:064x}')))
        self.assertTrue(bench.summarize(rows)['passed'])
        for j in (1,3,5):
            rows[j]['ns']['pipe'] = 25
        self.assertFalse(bench.summarize(rows)['passed'])
        with self.assertRaises(ValueError):
            bench.summarize(rows[1:])
        rows[0]['native']['pipe'] = rows[1]['native']['ordinary']
        with self.assertRaises(ValueError):
            bench.summarize(rows)


class SealedComparison(unittest.TestCase):
    def test_provenance_and_results_in_both_clock_modes(self):
        import run_phase4_pixel_pipe_v2 as stepped
        for study,pin,expected in [(bench,'7278d78029235d6bc6a5a72e6b7dd909a02e1c87a2c18684511bc8920643dffa',False),
                                   (stepped,'5d162bbabd444cf04504cc9070a78b3ea3250b4eb356e5f42b7ad5b213f03d4c',True)]:
            home = study.HOME
            self.assertEqual(sha(home/'summary.json'),pin)
            summary = read(home/'summary.json')
            self.assertEqual(sha(home/'start.json'),summary['start'])
            self.assertEqual(read(home/'start.json'),study.registration())
            self.assertEqual(sha(home/'pairs.json'),summary['pairs'])
            self.assertEqual(summary['passed'],expected)
            self.assertTrue(summary['instance']['exited'] and summary['instance']['ports_free'])
            self.assertTrue(summary['transport_only'])
            self.assertFalse(summary['real_time_claim'] or summary['online_control'] or summary['qualification'])
            self.assertEqual(summary['matched'],20)
            self.assertEqual(summary['roles']['work']['faster'],10)
            self.assertEqual(summary['roles']['review']['faster'],10 if expected else 6)
            for k,v in study.summarize(read(home/'pairs.json')).items():
                self.assertEqual(summary[k],v,k)

    def test_stepped_comparison_rejects_an_earlier_stamp(self):
        import run_phase4_pixel_pipe_v2 as stepped
        rows = read(stepped.HOME/'pairs.json')
        rows[7]['stamp'] = rows[6]['stamp']
        with self.assertRaises(ValueError):
            stepped.summarize(rows)


if __name__ == '__main__':
    unittest.main()
