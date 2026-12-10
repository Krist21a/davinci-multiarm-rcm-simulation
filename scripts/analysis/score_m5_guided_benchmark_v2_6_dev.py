"""Use the frozen v2.4 endpoint and withdrawal grading on the v2.6 positives."""
import score_m5_guided_benchmark_v2_4 as base

ID = 'm5_guided_benchmark_v2_6_dev'
SPEC = base.ROOT/f'config/task/{ID}.json'
registration = base.bind(base.registration, ID=ID, __file__=__file__)
predict = base.bind(base.predict, SPEC=SPEC, registration=registration)
score = base.bind(base.score, SPEC=SPEC, registration=registration)

if __name__=='__main__':
    # The shared positive-only CLI otherwise replaces predict with the older binding.
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('predict','score'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frames',type=Path)
    a = parser.parse_args()
    file = a.out/'positive_predictions.json'
    if a.stage=='predict':
        if a.frames is None:
            parser.error('--frames required for predict')
        base.bind(predict,write=lambda path,data:base.write(file,data))(a.out,a.frames)
    else:
        score(a.out,file,True)
