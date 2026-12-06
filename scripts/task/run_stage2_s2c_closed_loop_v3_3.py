"""The v2 motion controller is unchanged. Only the registered worker executable changes."""
from pathlib import Path
import subprocess
import sys
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import run_stage2_s2c_closed_loop_v2 as base
import s2c_protocol_v3_3 as c


class Pipe(base.Pipe):
    def start(self):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_online_perception_v3_3.py'),
            self.mem.name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def read():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=read,daemon=True).start();ack=self.receive(180)
        assert ack['ready'] is True and ack['warmups']==5
        return ack


episode=c.monitored(c.bind(base.episode,c=c,Pipe=Pipe))
main=c.bind(base.main,c=c,episode=episode)


if __name__=='__main__':main()
