"""Report external transfer diagnostics separately from the synthetic benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from customerpulse import Analyzer, AnalysisConfig
from customerpulse.data_io import load_emails
from customerpulse.artifacts import write_json


def run(folder, model, output, llm_config=None):
    if output.exists(): raise ValueError('Output exists; choose a new path')
    emails=load_emails(folder/'emails.jsonl')
    labels=json.loads((folder/'labels.json').read_text()) if (folder/'labels.json').exists() else None
    configurations={'rules':AnalysisConfig(), 'tfidf':AnalysisConfig(method='tfidf',model_path=model)}
    if llm_config:
        configurations['llm']=AnalysisConfig.from_dict(json.loads(llm_config.read_text()))
    methods={}
    for method, config in configurations.items():
        engine=Analyzer(config)
        findings=engine.analyze(emails)['findings']
        counts={cat:len({f.email_id for f in findings if f.category==cat})
                for cat in ('product_interest','purchase_plan','follow_up')}
        report=dict(email_count=len(emails),positive_email_counts=counts,
                    evidence_integrity=all(next(e.body for e in emails if e.email_id==f.email_id)[f.start:f.end]==f.evidence for f in findings),
                    findings=[f.to_dict() for f in findings])
        if engine.llm_engine: report['runtime']=engine.llm_engine.last_run
        if labels is not None:
            predicted={f.email_id for f in findings if f.category=='follow_up'}
            tp=sum(v and k in predicted for k,v in labels.items());fp=sum(not v and k in predicted for k,v in labels.items())
            fn=sum(v and k not in predicted for k,v in labels.items());tn=sum(not v and k not in predicted for k,v in labels.items())
            report['action_intent_proxy']=dict(tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
            report['errors']=[dict(email_id=e.email_id,body=e.body,source_action_intent=labels[e.email_id],
                                  predicted_follow_up=e.email_id in predicted) for e in emails if labels[e.email_id]!=(e.email_id in predicted)]
        methods[method]=report
    write_json(output,dict(provenance=json.loads((folder/'provenance.json').read_text()),methods=methods,
        limitations=('Source action-intent labels are only a proxy for follow_up; product_interest and purchase_plan are unannotated. Business-filtered balanced excerpt sample, not representative enterprise email.' if labels else
                     'No target-task annotations. Positive output rate is descriptive, not accuracy or a measured false-positive rate. Random synthetic prose is not a realistic email benchmark.')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--llm-config',type=Path)
    a=p.parse_args();run(a.dataset,a.model,a.output,a.llm_config)
