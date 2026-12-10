"""Score v2.3 with the exact same optical and structural gates as v2.2."""
import score_m5_guided_benchmark_v2_2 as base

ID = 'm5_guided_benchmark_v2_3'
SPEC = base.ROOT/f'config/task/{ID}.json'
registration = base.bind(base.registration,ID=ID,__file__=__file__)
predict = base.bind(base.predict,SPEC=SPEC,registration=registration)
score = base.bind(base.score,SPEC=SPEC,registration=registration)
main = base.bind(base.main,SPEC=SPEC,registration=registration,predict=predict,score=score)

if __name__=='__main__':
    main()
