"""One independent surface coordinate frame alongside the unmodified optical chart."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_continuation_view as prior
from phase4_continuation_view import work,window,capture
import phase4_stock_basis as stock
from phase4_plain_read import Unreadable


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as camera:
        yield camera


original = work.observe


def calibrated(arrays,constants):
    inputs = tuple(window.Window(a) for a in arrays)
    item = original(inputs,constants)
    item['stock'] = None
    if item.get('landmark') is not None:
        try:
            anchor,basis = stock.basis(*inputs)
            item['stock'] = dict(origin=anchor.tolist(),axes=basis.tolist())
        except Unreadable:
            pass
    return item


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=calibrated):
        work.worker()
