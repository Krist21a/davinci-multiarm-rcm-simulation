import sys


def observe(call,*args,**kwargs):
    saved=[]
    def trace(frame,event,arg):
        if frame.f_code is not call.__code__:return None
        if event=='return':saved.append(dict(frame.f_locals))
        return trace
    assert sys.gettrace() is None
    try:
        sys.settrace(trace);result=call(*args,**kwargs)
    finally:sys.settrace(None)
    assert len(saved)==1
    return result,saved[0]
