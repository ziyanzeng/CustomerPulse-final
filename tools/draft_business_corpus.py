"""Create frozen language variants from prescribed fictional intent scenarios.

This optional authoring step uses Gemini, not the classifier being trained. The
offline builder consumes the committed output and never needs an API key.
Labels are prescribed before drafting; independent semantic adjudication remains
pending. Sharing a generation/evaluation provider is a benchmark limitation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time

from business_scenarios import SCENARIOS, STYLES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tools/source'
SYSTEM = """Write fictional English/Chinese industrial carbon-materials emails from semantic plans.
Preserve exactly the requested actions, qualifications and facts in each block.
Do not add requests, purchase commitments, price requests, complaints or prior
relationships that the plan does not state. A courtesy is not a new action.
Return each block separately, in its prescribed order and with its supplied id.
Use natural buyer language, varied syntax and realistic short correspondence,
NOT scenario instructions, label names or a checklist. Do not mention this task.
Use at most two sentences per block. Avoid explicit meta-labels such as 'not spam'.
You may rephrase and use contractions, minor grammar errors or spacing variants.
Subject should be natural and concise, not a list of intent labels. Return JSON.
"""
SCHEMA = {'type':'object','required':['emails'],'properties':{'emails':{
    'type':'array','items':{'type':'object','required':['email_id','subject','blocks'],
    'properties':{'email_id':{'type':'string'},'subject':{'type':'string'},
    'blocks':{'type':'array','items':{'type':'object','required':['id','text'],
    'properties':{'id':{'type':'integer'},'text':{'type':'string'}}}}}}}}}


def plans():
    domains=json.loads((SOURCE/'domains.json').read_text())
    rng=random.Random(41005)
    pools={}
    for split,n in [('train',240),('validation',270),('test',90)]:
        pool=[i%len(SCENARIOS) for i in range(n)]
        rng.shuffle(pool);pools[split]=iter(pool)
    batches=[]
    for industry_index,(industry,sector_en,sector_zh,use_en,use_zh,materials) in enumerate(domains['INDUSTRIES']):
        for local in range(20):
            group=industry_index*20+local
            split='train' if local<8 else 'validation' if local<17 else 'test'
            cases=[next(pools[split]) for _ in range(5)]
            batch=[]
            for variant in range(10):
                li=int(variant>=5);lang=('en','zh')[li];case=cases[variant%5]
                material=materials[(group+variant%5)%len(materials)][li]
                price=700+(group*31+variant%5*17)%900
                args=dict(material=material,application=(use_en,use_zh)[li],
                    volume=(8,15,30,60,100,120)[(group+variant%5)%6],
                    port=domains['PORTS'][(group+variant%5)%6][li],price=price,
                    target=price-50-(group%4)*25,sample=(.5,1,2,3,5)[variant%5],code=56000+group*17+variant%5)
                blocks=[dict(id=i,labels=b['labels'],instruction=b[lang].format(**args)) for i,b in enumerate(SCENARIOS[case])]
                batch.append(dict(email_id=f'CP{601+group*10+variant:04d}',customer_id=f'BIZ{group+1:03d}',
                    date=f'2026-11-{1+(group+variant)%28:02d}',language=lang,split=split,
                    industry=industry,scenario_family=f'BIZ-{group+1:03d}',scenario=case,
                    style=STYLES[(group*3+variant)%len(STYLES)],sector=(sector_en,sector_zh)[li],
                    blocks=blocks))
            batches.append(batch)
    return batches


def validate(batch, raw):
    value=json.loads(raw)
    rows=value.get('emails',[])
    if len(rows)!=len(batch) or {r.get('email_id') for r in rows}!={p['email_id'] for p in batch}:
        raise ValueError('Incomplete or duplicated email ids')
    by_id={r['email_id']:r for r in rows}
    result=[]
    for plan in batch:
        row=by_id[plan['email_id']]
        if not isinstance(row.get('subject'),str) or not row['subject'].strip():raise ValueError('Missing subject')
        blocks=row.get('blocks',[])
        if [b.get('id') for b in blocks]!=list(range(len(plan['blocks']))):raise ValueError('Block ids differ')
        if any(not isinstance(b.get('text'),str) or not b['text'].strip() for b in blocks):raise ValueError('Empty block')
        if any(len(b['text'])>2200 for b in blocks):raise ValueError('Oversized block')
        result.append(dict(plan,subject=row['subject'].strip(),drafts=[b['text'].strip() for b in blocks]))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--key-file',type=Path);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    from google import genai
    from google.genai import types
    key=args.key_file.read_text().strip() if args.key_file else os.environ['GEMINI_API_KEY']
    batches=plans();cache=ROOT/'outputs/corpus-drafts';cache.mkdir(parents=True,exist_ok=True)
    lock=threading.Lock();last=[0.]
    def draft(index,batch):
        signature=hashlib.sha256(json.dumps([SYSTEM,batch],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        target=cache/f'{index:03d}-{signature[:12]}.json'
        if target.exists():return json.loads(target.read_text())
        payload=[{k:v for k,v in p.items() if k in ('email_id','language','sector','style')}|
            {'blocks':[{'id':b['id'],'instruction':b['instruction']} for b in p['blocks']]} for p in batch]
        for attempt in range(4):
            try:
                with lock:
                    delay=max(0,4.2-(time.monotonic()-last[0]))
                    if delay:time.sleep(delay)
                    last[0]=time.monotonic()
                with genai.Client(api_key=key,http_options=types.HttpOptions(timeout=120000)) as client:
                    response=client.models.generate_content(model='gemini-3.5-flash-lite',
                        contents=json.dumps(payload,ensure_ascii=False),config=types.GenerateContentConfig(
                        system_instruction=SYSTEM,temperature=.8,response_mime_type='application/json',
                        response_json_schema=SCHEMA,max_output_tokens=16000))
                result=validate(batch,response.text)
                target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result
            except Exception as exc:
                # Never echo provider exceptions: they may contain credentials or payloads.
                print(f'Batch {index}: retry {attempt+1} ({type(exc).__name__})',flush=True)
                if attempt==3:raise RuntimeError(f'Batch {index} failed') from None
                time.sleep(3*(attempt+1))
    all_rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(draft,i,b) for i,b in enumerate(batches)]
        for number,job in enumerate(as_completed(jobs),1):
            all_rows.extend(job.result());print(f'Drafted {number}/{len(batches)} groups',flush=True)
    all_rows.sort(key=lambda r:r['email_id'])
    (SOURCE/'business-expansion.json').write_text(json.dumps(dict(
        protocol='Prescribed scenario intents; Gemini language variation; structural validation; independent semantic adjudication pending.',
        drafting_model='gemini-3.5-flash-lite',emails=all_rows),ensure_ascii=False,indent=2)+'\n')
    print('Saved 1200 frozen variants for offline rebuilding.',flush=True)


if __name__=='__main__':main()
