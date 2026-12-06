from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import run_stage2_s2c_closed_loop_v3_6 as frozen
import s2c_protocol_v3_7 as c
Pipe=frozen.Pipe
Station=frozen.Station
episode=c.monitored(c.bind(frozen.base.episode,c=c,Station=Station,Pipe=Pipe,run_optical=frozen.optical_fsm.main,Stop=frozen.Stop))
main=c.bind(frozen.base.main,c=c,episode=episode)
if __name__=='__main__':main()
