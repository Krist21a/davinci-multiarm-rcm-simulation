"""Use the registered native tensor shape for the five synthetic warmups."""
import phase4_hold_alignment_worker as worker


if __name__=='__main__':
    worker.SHAPE = worker.native.SHAPE
    worker.run()
