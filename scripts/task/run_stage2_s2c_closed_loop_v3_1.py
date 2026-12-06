"""Registered v3.1 runner binding. The motion controller and numeric assets are unchanged."""
import run_stage2_s2c_closed_loop_v3 as orig
import s2c_protocol_v3_1 as c

Pipe=orig.Pipe
episode=c.bind(orig.base.episode,c=c,Pipe=Pipe)
main=c.bind(orig.base.main,c=c,episode=episode)


if __name__=='__main__':
    main()
