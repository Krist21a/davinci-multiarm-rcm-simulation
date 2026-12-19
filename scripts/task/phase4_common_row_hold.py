"""Require the same physical samples. Mask population is a per-path visibility diagnostic."""
import phase4_complementary_hold as first
from phase4_complementary_hold import (ANCHORS,check,paired,span,source,agree,incompatible,
                                       combinations,assess,consecutive,review)


def identical(a,b):
    """Only the population of the separately tracked sheet masks may differ."""
    return (a==dict(b,facts=dict(b['facts'],sheet_pixels=a['facts']['sheet_pixels']))
            and all(x['facts']['sheet_pixels']>0 and source.sensor.visibility.inspect(x)['good']
                    for x in (a,b)))


def track(events,near):
    # v1 has already checked the raw alarm branches, correspondence identities and both
    # near widths, even if it rejected a difference in the image-wide mask statistics.
    out = first.track(events,near)
    if out['reason']!='incomplete':
        return out
    a = out['current']
    event = events[ANCHORS[-1]]
    initial = event['initial_reply']
    b = paired.paired(initial['current'],event['adjacent']['reply']['current'])
    b['measurement'] = span(initial,b)
    out['mask_counts'] = [x['facts']['sheet_pixels'] for x in (a,b)]
    m = a['measurement']
    rows = m['rows']
    if not identical(a,b) or len(rows)<3 or m['action']!='in_band':
        return out
    references = [v['reply']['current'] for v in near.values()]
    views = [*references,a]
    tests = [span(x,y) for x,y in combinations(views,2)]
    out.update(complete=True,reason='unstable',relative=tests)
    if not all(x['rows']==rows and x['action']=='in_band' for x in
               [*tests,*(v['measurement'] for v in references)]) or not agree(views,rows):
        return out
    wrong = incompatible(event['supplement']['direct'],views,rows)
    start,end = event['ids']
    return dict(out,usable=bool(wrong),reason='different_landmark' if wrong else 'unexplained',
                incompatible=wrong,ids=[start,*(v['ids'][1] for v in near.values()),end])
