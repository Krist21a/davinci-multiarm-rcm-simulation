"""Use unchanged v3 regressions and scoring in a separate write-once v3.1 namespace."""
import sys

import s2c_protocol_v3_1 as c
import s2c_score_v3 as v3


regress=c.bind(v3.regress,c=c)
live=c.bind(v3.live,c=c)
seal=c.bind(v3.seal,c=c,live=live)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1] in ('main','learning'):
        c.require_smoke();regress(sys.argv[1])
    else:raise ValueError('unknown phase')
