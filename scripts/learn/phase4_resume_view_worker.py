"""One locked reference and up to four consecutive new WORK captures for optical feedback."""
from phase4_field_landmarks_worker import frozen,shared_memory,np,json,locate,send,sys


def main(name):
    frozen.install_boundary()
    w = frozen.OpticalWorker()
    mem = shared_memory.SharedMemory(name=name)
    rgb = np.ndarray((960,1280,3),np.uint8,buffer=mem.buf)
    z = np.ndarray((960,1280),np.float32,buffer=mem.buf,offset=rgb.nbytes)
    try:
        send(dict(ready=True))
        reference,serial = None,-1
        for line in sys.stdin:
            msg = json.loads(line)
            if msg=={'wake':True}:
                send(w.wake())
                continue
            if set(msg)!={'image'} or type(msg['image']) is not int or msg['image'] not in range(5):
                raise ValueError('invalid optical message')
            i = msg['image']
            if i==0:
                reference = None
            elif reference is None or i!=serial+1:
                raise ValueError('out of sequence')
            token,result = locate(w,rgb,z,reference)
            if i==0:
                reference = token
            serial = i
            send(dict(result,image=i))
    finally:
        del rgb,z
        mem.close()
        w.close()


if __name__=='__main__':
    main(sys.argv[1])
