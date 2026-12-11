"""Reproduce the validation-only classifier sweep and threshold search."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from customerpulse.workbench import Workspace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    workspace=Workspace(args.workspace)
    initial=workspace.settings()
    best=None
    for c in (0.1,1.0,10.0,100.0):
        settings=deepcopy(initial)
        settings['tfidf']['training']['C']=c
        settings,metadata=workspace.train(settings)
        for threshold in (0.2,0.35,0.5,0.65):
            settings['tfidf']['thresholds']={cat:threshold for cat in settings['tfidf']['thresholds']}
            run=workspace.benchmark(settings,methods=('tfidf',))
            metric=run['methods']['tfidf']['metrics']['validation']
            rank=(metric['macro_f1'],metric['micro_f1'])
            print(f"C={c:g} threshold={threshold:g} macro-F1={rank[0]:.4f} micro-F1={rank[1]:.4f} fit={metadata['training_seconds']:.3f}s")
            if best is None or rank>best[0]:best=(rank,deepcopy(settings))
    settings,report=workspace.tune_thresholds(best[1])
    workspace.save_settings(settings)
    run=workspace.benchmark(settings,methods=('tfidf',))
    print(f"Selected validation macro-F1={report['after'][0]:.4f}; saved experiment {run['run_id']}")


if __name__=='__main__':main()
