"""Export a completed workspace run without calling a model or replacing files."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from customerpulse import __version__
from customerpulse.annotations import dataset_identity, read_json
from customerpulse.artifacts import write_json
from customerpulse.experiments import compare_methods
from customerpulse.schemas import Finding
from customerpulse.workbench import Workspace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    w=Workspace(args.workspace);run=read_json(args.run)
    if run['dataset']!=dataset_identity(w.manifest) or run['reference_digest']!=w.reference_digest:
        p.error('Dataset or reference identity does not match this run')
    if set(run['methods'])!={'rules','tfidf','gemini'} or any(v['coverage']!=1 for v in run['methods'].values()):
        p.error('All three methods must have complete coverage')
    if any(args.output_dir.glob('*.json')):
        p.error('Output directory already contains JSON artifacts; choose a new directory')
    test=w.select('test');ids={e.email_id for e in test}
    if not ids <= set(run['email_ids']):p.error('Run does not contain the entire test split')
    predictions={method:[Finding(**f) for f in result['findings'] if f['email_id'] in ids] for method,result in run['methods'].items()}
    reports=compare_methods(test,w.records,predictions=predictions)
    errors={method:report.pop('errors') for method,report in reports.items()}
    review={method:report.pop('evidence_review') for method,report in reports.items()}
    result=dict(dataset=run['dataset'],reference_digest=run['reference_digest'],split='test',email_count=len(test),
                methods=reports,by_language={lang:{method:value['metrics']['test']['by_language'][lang] for method,value in run['methods'].items()} for lang in ('en','zh')},
                limitations=run['limitation'],source_run_id=run['run_id'])
    for languages in result['by_language'].values():
        for report in languages.values():report.pop('errors',None)
    files={'metrics.json':result,'errors.json':errors,'evidence-review.json':review,'frozen-config.json':run['configuration']}
    for name,value in files.items():write_json(args.output_dir/name,value)
    paths={'emails':w.root/'data/research/emails.jsonl','manifest':w.root/'data/research/manifest.json','annotations':w.root/'data/annotations/annotations.json',
           'model':w.root/run['configuration']['tfidf']['model_path'],'settings':args.output_dir/'frozen-config.json','requirements':w.root/'requirements-lock.txt'}
    write_json(args.output_dir/'run-manifest.json',dict(package_version=__version__,python_version=platform.python_version(),
        dataset=run['dataset'],reference_digest=run['reference_digest'],source_run_id=run['run_id'],configuration=run['configuration'],
        input_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
        output_sha256={name:hashlib.sha256((args.output_dir/name).read_bytes()).hexdigest() for name in files},
        model_metadata=run['methods']['tfidf']['model_metadata'],
        runtime={method:{key:r[key] for key in ('elapsed_seconds','cache_hits','coverage')} for method,r in run['methods'].items()},
        reproduction=['python tools/search_classifier.py --output outputs/reproduced-search','customerpulse benchmark --workspace . --split all',
                      'python tools/export_evaluation.py --run outputs/workbench/runs/NEW_RUN.json --output-dir NEW_RESULTS_DIR'],
        protocol='Settings selected using validation, frozen before the all-split run. Held-out synthetic scenarios were excluded from selection. This is not a claim of real-enterprise performance.'))
    print(args.output_dir)

if __name__=='__main__':main()
