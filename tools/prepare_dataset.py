"""Rebuild the versioned bilingual business corpus from frozen authored sources.

No network, model inference or annotation prediction occurs during rebuilding.
All records are fictional. Scenario references are structurally validated, not
independently human-adjudicated. See the manifest for the drafting protocol.
"""
import json
from pathlib import Path
import re
import sys
from collections import Counter
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from customerpulse.annotations import fingerprint, make_document, validate_document
from customerpulse.schemas import Email, CATEGORIES
from customerpulse.preprocessing import sentences
from training_contrasts import rows as training_contrasts

SOURCE=ROOT/'tools/source'


def joined_block(text):
    """One exact evidence sentence per prescribed semantic block.

    A multi-action block supports all its prescribed labels together. Sentence
    terminators inside the block become semicolons so no individual half is
    incorrectly labelled as supporting an action expressed only in the other.
    """
    spans=list(sentences(text))
    if not spans:raise ValueError('Empty authored block')
    pieces=[s.rstrip('.!?。！？').strip() for s,_,_ in spans]
    separator='；' if re.search('[\u4e00-\u9fff]',text) else '; '
    end=text[-1] if text[-1] in '.!?。！？' else ('。' if separator=='；' else '.')
    return separator.join(pieces)+end


def build():
    legacy=json.loads((SOURCE/'carbon-v4.json').read_text())
    old_manifest=json.loads((SOURCE/'carbon-v4-manifest.json').read_text())
    source=json.loads((SOURCE/'business-expansion.json').read_text())
    emails=[Email(**e) for e in legacy['emails']]
    entries=[dict(e,split='train',origin='legacy-reviewed') for e in old_manifest['entries']]
    refs=legacy['annotations']
    for r in refs:r['notes']='Legacy scenario-authored reference; moved to training because the old evaluation was inspected. Independent adjudication pending.'
    contrasts=training_contrasts()
    assert len(contrasts)==50
    for index in range(100):
        entry=entries[index];li=int(entry['language']=='zh');clauses=contrasts[index//2]
        texts=[clause[1+li] for clause in clauses];body='\n'.join(texts)
        original=emails[index];labels=set();evidence=[];cursor=0
        for (label_string,_,_),text in zip(clauses,texts):
            cats=label_string.split('+');labels.update(cats)
            for value,a,b in sentences(text):
                evidence.extend(dict(category=c,text=value,start=cursor+a,end=cursor+b) for c in cats)
            cursor+=len(text)+1
        emails[index]=Email(original.email_id,original.customer_id,original.date,
                            ('Material correspondence','材料业务往来')[li],body)
        refs[index]=dict(email_id=original.email_id,status='complete',labels=[c for c in CATEGORIES if c in labels],
            evidence=evidence,no_need=False,notes='Authored training-only intent boundary contrast; not a held-out evaluation example.')
        entry['origin']='training-contrast'
    for index,row in enumerate(source['emails']):
        li=int(row['language']=='zh')
        prefix=('Hello,\n\n','您好，\n\n')[li] if index%4==0 else ''
        blocks=[joined_block(text) for text in row['drafts']]
        body=prefix+'\n'.join(blocks)
        evidence=[];cursor=len(prefix);labels=set()
        for block,text in zip(row['blocks'],blocks):
            labels.update(block['labels'])
            for value,a,b in sentences(text):
                for cat in block['labels']:
                    evidence.append(dict(category=cat,text=value,start=cursor+a,end=cursor+b))
            cursor+=len(text)+1
        body+=('\n\nRegards,\nMaterials team '+row['customer_id'],'\n\n材料业务组 '+row['customer_id'])[li]
        # Explicitly quoted history is not a current request. All methods receive
        # the same current-message parser; original raw body remains exportable.
        if row['scenario']==33:
            body+=('\n\n> Claim your prize by sending your banking password.','\n\n> 恭喜中奖，请提供银行密码领取奖金。')[li]
        elif index%11==0:
            body+=('\n\n> Earlier message: Please send a quote and a sample.','\n\n> 旧邮件：请提供报价并寄送样品。')[li]
        email=Email(row['email_id'],row['customer_id'],row['date'],row['subject'],body)
        emails.append(email)
        entries.append({k:row[k] for k in ('email_id','split','scenario_family','language','industry')}|
                       dict(origin='business-expansion',scenario_type=row['scenario']))
        refs.append(dict(email_id=email.email_id,status='complete',labels=[c for c in CATEGORIES if c in labels],
            evidence=evidence,no_need=False,notes='Intent-first scenario reference. Language variation and exact span checks completed; independent semantic adjudication pending.'))
    # An exact-current-text duplicate links BIZ-064 and BIZ-080. Keep both in
    # training, swapping the independent BIZ-061 group into the held-out split.
    # This grouping correction precedes the frozen model search/evaluation.
    for entry in entries:
        if entry['scenario_family']=='BIZ-080':entry['split']='train'
        elif entry['scenario_family']=='BIZ-061':entry['split']='test'
    counts=dict(Counter(r['split'] for r in entries));languages=dict(Counter(r['language'] for r in entries))
    assert counts==dict(train=1080,validation=540,test=180),counts
    assert languages==dict(en=900,zh=900),languages
    assert len({e.email_id for e in emails})==1800
    labels={r['email_id']:r['labels'] for r in refs}
    category_counts={split:{lang:dict(Counter(c for e in entries if e['split']==split and e['language']==lang for c in labels[e['email_id']])) for lang in ('en','zh')} for split in counts}
    assert all(n[c]>0 for splits in category_counts.values() for n in splits.values() for c in CATEGORIES)
    manifest=dict(dataset_id='customerpulse-carbon-business-1800',version='5.0.0',
        fingerprint=fingerprint([asdict(e) for e in emails]),languages=['en','zh'],categories=list(CATEGORIES),
        industries=old_manifest['industries'],split_counts=counts,category_counts=category_counts,
        split_policy='The 600 legacy training slots contain 500 preserved messages and 100 authored boundary contrasts. Another 120 customer groups each contain five English/Chinese paired scenarios: 48 training, 54 validation, 18 test groups. BIZ-080 and BIZ-061 were swapped to keep a detected exact-text duplicate wholly in training before final fitting. Customers and paired variants never cross splits. Broad intent scenario types are deliberately shared.',
        annotation_protocol='Reference intents prescribed before drafting; frozen Gemini language variations of those scenarios; each semantic block supplies exact reference spans. Structural validation and sampled semantic review, not independent human adjudication. Blank annotator supports later correction.',
        intent_policy='Ten explicit intents. New sample requests differ from chasing existing samples; existing-price discussions differ from new quotes. Explicit tentative purchase plans qualify; indicative consumption does not. Current message only, excluding explicitly quoted history.',
        drafting_model=source['drafting_model'],
        limitation='Controlled synthetic corpus with shared broad scenario types and language-generation style across splits. Gemini was used for language variation and is also an evaluated method, creating potential provider/style bias. References are not independently adjudicated. Scores do not demonstrate real-enterprise performance. Old test records were moved to training, not reused for the new test.',
        entries=entries)
    doc=make_document(emails,manifest);doc['annotations']=refs
    validate_document(doc,emails,manifest)
    out=ROOT/'data/research';out.mkdir(parents=True,exist_ok=True)
    for path,value in [(out/'manifest.json',manifest),(ROOT/'data/annotations/annotations.json',doc),(out/'annotations.blank.json',make_document(emails,manifest))]:
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'emails.jsonl').write_text(''.join(json.dumps(asdict(e),ensure_ascii=False)+'\n' for e in emails),encoding='utf-8')
    print('Prepared 1800 carbon-business emails: 900 EN / 900 ZH; 1080 / 540 / 180; 10 categories.')


if __name__=='__main__':build()
