"""Use the two measured side walls only at a stationary, passive final confirmation."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_paired_wall as pair
from phase4_paired_wall import single,source,check,CHOICE


class Optical(single.Optical):
    def final(self,previous,denied):
        # Only the first call is from the initial loaded view to the second stop.
        # The ordinary adjacent observer can make subsequent calls on the same pipe.
        first = True

        def read(choice,frames):
            nonlocal first
            if not first:
                return self(choice,frames)
            first = False
            check(choice==CHOICE,'different terminal camera')
            reply = self.call(choice,frames)
            samples = reply.pop('wall_samples',[])
            if not samples or reply['current']['measurement']['action']!='missing':
                return reply
            anchor,now = frames
            ids = [source.sensor.optics.fingerprint(p) for p in (anchor,previous,now)]
            check(len(set(ids))==3,'reused terminal image')
            before = self.call(choice,(anchor,previous))
            earlier = before.pop('wall_samples',[])
            forward = self(choice,(previous,now))
            try:
                if before['current']['measurement']['action']!='missing':
                    return single.replace(reply,before,forward,samples,ids)
                # In this case V9 could not use the first image as a direct reference.
                # Both measured depths, both flow directions and the loaded anchor are mandatory.
                reverse = self(choice,(now,previous))
                return pair.compare(before,reply,forward,reverse,earlier,samples,ids)
            except ValueError as exc:
                denied.append(dict(reply,wall_refusal=str(exc)))
                return reply
        return read


@contextmanager
def development():
    with patch.object(single,'Optical',Optical),single.development():
        yield
