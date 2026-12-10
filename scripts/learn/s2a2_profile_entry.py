"""Preserve keyword defaults on a private diagnostic copy, not the frozen Reader."""
from pathlib import Path

import s2a2_io as io
import s2a2_latency as study


def main():
    io.start('latency')
    # FunctionType copies code, not __kwdefaults__. Both omitted stream arguments must
    # retain their original None defaults when profiling the alternative on one stream.
    factory=study.cached_estimate
    def copied_defaults(reader):
        fn,counters=factory(reader)
        fn.__func__.__kwdefaults__=dict(study.pose42.Reader.estimate.__kwdefaults__)
        return fn,counters
    study.cached_estimate=copied_defaults
    io.put(io.OUT/'profile_entry_binding.json',dict(source=io.key(Path(__file__).resolve()),
        sha256=io.sha(Path(__file__)),parent_registration_sha256=io.sha(io.OUT/'registration.json'),
        reason='Pre-timing callable metadata correction. Copy the frozen method keyword defaults onto its private profiler copy. No changes to the cohort, primary solve, objective, cache rule or timing protocol.'))
    study.main()


if __name__=='__main__':
    main()
