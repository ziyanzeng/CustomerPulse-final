"""Audit corpus coverage and leakage without fitting or scoring a classifier."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from customerpulse.annotations import load_dataset,load_annotations,fingerprint
from customerpulse.data_io import ROOT
from customerpulse.preprocessing import active_sentences
from customerpulse.schemas import CATEGORIES


def audit():
    emails,manifest=load_dataset();records=load_annotations(ROOT/'data/annotations/annotations.json',emails,manifest)
    entries={r['email_id']:r for r in manifest['entries']}
    groups=defaultdict(set)
    for e in emails:
        active=' '.join(s for s,_,_ in active_sentences(e.body))
        # Exact text check, ignoring only salutations/sign-off and whitespace.
        active=re.sub(r'(?i)^(hello,?|hi,?|您好，)\s*','',active)
        active=re.sub(r'(?i)(regards,? materials team BIZ\d+|材料业务组 BIZ\d+)$','',active)
        groups[re.sub(r'\s+',' ',active.strip().lower())].add(entries[e.email_id]['split'])
    duplicates=sum(len(v)>1 for v in groups.values())
    result=dict(dataset=manifest['dataset_id'],fingerprint=manifest['fingerprint'],
        counts=manifest['split_counts'],languages=dict(Counter(r['language'] for r in entries.values())),
        label_counts={s:dict(Counter(c for e in emails if entries[e.email_id]['split']==s for c in records[e.email_id]['labels'])) for s in ('train','validation','test')},
        label_cardinality=dict(Counter(len(r['labels']) for r in records.values())),
        exact_current_text_duplicates_across_splits=duplicates,
        legacy_records_in_holdout=sum(r.get('origin')=='legacy-reviewed' and r['split']!='train' for r in entries.values()),
        quoted_history_messages=sum('> ' in e.body for e in emails),
        reference_digest=fingerprint(records),
        annotation_review='Scenario references structurally validated. A sample of training drafts was inspected for category boundaries. Independent adjudication remains pending.',
        semantic_reviewed_training_draft_ids=['CP0614','CP0619','CP0635','CP0640','CP0654','CP0659','CP0671','CP0676','CP0803','CP0805','CP0808','CP0810','CP0822','CP0827','CP0831','CP0836','CP0851','CP0856','CP0861','CP0866'],
        limitations=manifest['limitation'])
    return result


if __name__=='__main__':
    result=audit();target=ROOT/'artifacts/dataset-audit.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
