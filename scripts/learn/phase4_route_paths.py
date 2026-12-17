"""Trace actual calibrated reference rays. No fallback and no control channel."""
from unittest.mock import patch

from phase4_reference_canonical_worker import canonical
import phase4_reference_paths as paths


if __name__=='__main__':
    import s2u3b_slit_net_v5 as model

    native = model.origin

    def registered(logits,size):
        assert size==128
        return canonical(native(logits,size))

    with patch.object(model,'origin',registered):
        paths.main()
