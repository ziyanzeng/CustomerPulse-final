"""Search TF-IDF parameters without calling Gemini or evaluating test data."""
import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from customerpulse.classifier import save_model
from customerpulse.workbench import Workspace, new_id
from customerpulse.tuning import run_search


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--apply',action='store_true',help='Save the winner as a new model, activate its settings and rescore validation with TF-IDF only')
    args=parser.parse_args()
    workspace=Workspace(args.workspace)
    model,report,folder=run_search(workspace,output=args.output,progress=lambda r:print(json.dumps(r),flush=True))
    print(json.dumps({k:v for k,v in report.items() if k not in ('trials','train_ids','validation_ids')},indent=2))
    print('Saved to',folder)
    if args.apply:
        path=workspace.store/'models'/(new_id()+'.joblib')
        save_model(model,path)
        settings=workspace.settings()
        settings['tfidf'].update(training=deepcopy(report['training']),thresholds=deepcopy(report['thresholds']),model_path=str(path.relative_to(workspace.root)))
        workspace.model(settings)  # Reject stale dataset/reference/model identity before activating it.
        workspace.save_settings(settings)
        run=workspace.benchmark(settings,'validation',methods=('tfidf',))
        print('Applied winner; validation experiment:',run['run_id'])


if __name__=='__main__':
    main()
