"""Analysis workbench and reference dataset browser for CustomerPulse."""
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import re
from uuid import uuid4

import pandas as pd
import streamlit as st

from customerpulse.annotations import fingerprint
from customerpulse.schemas import CATEGORIES, Email
from customerpulse.workbench import Workspace, METHODS, method_signature, merge_live_results
from customerpulse.llm import PROMPT

ROOT = Path(__file__).resolve().parent
NAMES = {'rules':'Rules', 'tfidf':'TF-IDF classifier', 'gemini':'Gemini'}
LABELS = {c:c.replace('_',' ').title() for c in CATEGORIES}
st.set_page_config(page_title='CustomerPulse Workbench', page_icon='✉', layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1550px}div[data-testid="stMetric"]{border:1px solid #dce5ee;border-radius:10px;padding:14px}code{white-space:pre-wrap}h1{letter-spacing:-.035em}</style>''',unsafe_allow_html=True)
try:
    workspace = Workspace(ROOT)
    settings = workspace.settings()
except (ValueError, OSError) as exc:
    st.error(f'Workspace could not be loaded: {exc}')
    st.stop()


def persist(updated):
    workspace.save_settings(updated)
    st.session_state['notice'] = 'Configuration saved. Both analysis pages use these settings.'
    st.rerun()


def run_benchmark(updated, split, fresh=False, methods=METHODS):
    bar = st.progress(0.0, text='Starting analysis')
    run = workspace.benchmark(updated,split,methods=methods,fresh=fresh,progress=lambda fraction,text:bar.progress(fraction,text=text))
    bar.empty()
    st.session_state['display_run'] = run['run_id']
    return run


def findings_view(result, email):
    if email.email_id not in result['completed_ids']:
        for failure in result['failures']:
            if email.email_id in failure['email_ids']:
                st.error(failure['message'])
        return
    findings = [f for f in result['findings'] if f['email_id']==email.email_id]
    labels = sorted({f['category'] for f in findings},key=CATEGORIES.index)
    st.write(' · '.join(LABELS[c] for c in labels) or 'No category above threshold / uncertain')
    for f in findings:
        st.caption(f"{LABELS[f['category']]} · characters {f['start']}–{f['end']}")
        st.code(f['evidence'],language=None,wrap_lines=True)
        fields = [', '.join(f['products'])] if f['products'] else []
        fields += [f[k] for k in ('quantity','timing') if f.get(k)]
        fields += [v['text'] for key in ('product_codes','price_mentions','trade_terms') for v in f.get(key,[])]
        if f.get('quantity_mentions'):
            fields += [v['role'] + ': ' + v['text'] for v in f['quantity_mentions']]
        if fields:
            st.caption(' · '.join(fields))


def dashboard():
    st.subheader('Compare the three methods with reference annotations')
    st.caption('Precision = correct predicted labels / predicted labels. Recall = recovered reference labels / reference labels. F1 balances both. Exact match requires the entire label set to match.')
    left,right = st.columns([2,1])
    split = left.selectbox('Analysis scope', ['validation','all','train','test'],
                           format_func=lambda x:f"{x.title()} · {len(workspace.select(x)):,} emails" + {'validation':' (tuning)','train':' (fit diagnostics)','test':' (frozen comparison)','all':''}[x])
    fresh = right.checkbox('Make fresh Gemini API requests',value=False,help='Unchecked reuses previously saved responses only when email text, prompt, provider settings and product aliases match. Cached results are labeled.')
    if split=='test':
        st.info('Use this split after choosing settings on validation. These are held-out synthetic scenarios. Keep them out of parameter selection; they do not establish real-enterprise email performance.')
    buttons=st.columns(4)
    if buttons[0].button('Run all three methods',type='primary',key='benchmark_run'):
        run_benchmark(settings,split,fresh)
    for column,method in zip(buttons[1:],METHODS):
        if column.button('Run '+NAMES[method],key='benchmark_'+method):
            run_benchmark(settings,split,fresh,methods=(method,))
    history = workspace.history()
    if not history:
        st.info('Run a comparison to create the first reproducible experiment.')
        return
    latest=st.checkbox('Compare latest result from each method',value=True,
                       help='Independent runs are kept side by side for the selected dataset scope. Each card identifies its saved configuration.')
    if latest:
        run=workspace.latest_comparison(split,history)
        st.caption('Comparison of saved method runs. Only the selected button starts analysis; the other cards retain their saved outputs.')
    else:
        ids = [r['run_id'] for r in history]
        current = st.session_state.get('display_run', ids[0])
        selected = st.selectbox('Saved experiment',ids,index=ids.index(current) if current in ids else 0,
                                format_func=lambda key:next(f"{r['run_id']} · {r['split']} · {', '.join(NAMES[m] for m in r['methods'])}" for r in history if r['run_id']==key))
        run=next(r for r in history if r['run_id']==selected)
        if run['configuration_digest'] != fingerprint(settings):
            st.warning('These results use an earlier configuration. Run again to evaluate the saved current settings.')
    available = [s for s in ('validation','test','train','all') if any(s in r['metrics'] for r in run['methods'].values())]
    if not available:
        st.info('No scored result for this scope yet. Run a method to populate the dashboard.')
        for method,result in run['methods'].items():
            for failure in result['failures']:
                st.error(f"{NAMES[method]}: {failure['message']}")
        return
    metric_split = st.radio('Show scores for',available,horizontal=True,key='metric_split')
    lang = st.radio('Language',['Overall','English','Chinese'],horizontal=True)
    rows=[]
    for col,method in zip(st.columns(3),METHODS):
        result=run['methods'].get(method)
        with col:
            st.markdown('### '+NAMES[method])
            if result is None:
                st.info('No saved result for this scope. Run this method to populate the card.')
                continue
            source=run.get('method_sources',{}).get(method)
            if source:
                st.caption('Saved run: '+source['run_id'])
                if source['signature']!=method_signature(settings,method):
                    st.warning('Settings changed for this method. Run it again to refresh this card.')
            report=result['metrics'].get(metric_split)
            if report and lang!='Overall':
                report=report['by_language'].get('en' if lang=='English' else 'zh')
            if not report:
                st.warning('No completed predictions for this selection.')
            else:
                st.metric('Micro F1',f"{report['micro_f1']:.1%}")
                st.write(f"**Precision** {report['micro_precision']:.1%} · **Recall** {report['micro_recall']:.1%}")
                st.write(f"**Macro F1** {report['macro_f1']:.1%} · **Exact match** {report['exact_match_accuracy']:.1%}")
                st.caption(f"{report['email_count']} scored emails in this view. Whole run: {source['email_count'] if source else len(run['email_ids'])} emails · {result['elapsed_seconds']:.3f}s · {result['cache_hits']} cached.")
                if result['coverage']<1:
                    st.warning(f"Coverage {result['coverage']:.1%}. Failed requests are unscored, not negative predictions.")
                evidence=report['evidence']
                st.caption(f"Evidence: source integrity {'passed' if evidence['exact_source_integrity'] else 'FAILED'} · reference span precision {evidence['reference_precision']:.1%} / recall {evidence['reference_recall']:.1%}")
                rows += [dict(Method=NAMES[method],Category=LABELS[c],Precision=v['precision'],Recall=v['recall'],F1=v['f1'],Support=v['support'],TP=v['tp'],FP=v['fp'],FN=v['fn']) for c,v in report['per_category'].items()]
            for failure in result['failures']:
                st.error(f"{len(failure['email_ids'])} failed: {failure['message']}")
    if rows:
        st.bar_chart(pd.DataFrame(rows).pivot(index='Category',columns='Method',values='F1'),stack=False,height=280)
        with st.expander('Per-category precision, recall, F1 and error counts'):
            st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.subheader('Inspect reference labels, predictions and exact evidence')
    subset=[e for e in workspace.emails if e.email_id in run['email_ids'] and (metric_split=='all' or workspace.entries[e.email_id]['split']==metric_split) and (lang=='Overall' or workspace.entries[e.email_id]['language']==('en' if lang=='English' else 'zh'))]
    errors_only=st.checkbox('Show only errors or failed analyses',value=True)
    search=st.text_input('Find email ID, customer, subject or body',key='benchmark_search')
    def is_error(email):
        for result in run['methods'].values():
            predicted={f['category'] for f in result['findings'] if f['email_id']==email.email_id}
            if email.email_id not in result['completed_ids'] or predicted!=set(workspace.records[email.email_id]['labels']):
                return True
        return False
    subset=[e for e in subset if (not errors_only or is_error(e)) and search.casefold() in ' '.join(as_text for as_text in (e.email_id,e.customer_id,e.subject,e.body)).casefold()]
    if subset:
        eid=st.selectbox('Email', [e.email_id for e in subset],format_func=lambda key:next(f'{e.email_id} · {e.subject}' for e in subset if e.email_id==key))
        email=next(e for e in subset if e.email_id==eid)
        st.caption(f'{email.customer_id} · {email.date} · {workspace.entries[eid]["language"]}')
        st.code(email.body,language=None,wrap_lines=True)
        st.write('**Reference:** '+', '.join(LABELS[c] for c in workspace.records[eid]['labels']))
        with st.expander('Reference evidence'):
            for ev in workspace.records[eid]['evidence']:
                st.write(f"{LABELS[ev['category']]} [{ev['start']}:{ev['end']}]")
                st.code(ev['text'],language=None,wrap_lines=True)
        for col,method in zip(st.columns(3),METHODS):
            with col:
                st.markdown('**'+NAMES[method]+'**')
                if method in run['methods']:
                    findings_view(run['methods'][method],email)
    else:
        st.info('No emails match this selection.')
    st.download_button('Export experiment JSON',json.dumps(run,ensure_ascii=False,indent=2),file_name=run['run_id']+'.json',mime='application/json')
    with st.expander('Dataset and evaluation protocol'):
        st.write(workspace.manifest['annotation_protocol'])
        st.write(workspace.manifest['limitation'])
        st.write('Evidence source integrity checks exact quotation. Reference span agreement measures agreement with one reference set, not independent semantic verification. Models receive the email text only; annotations are used for training or scoring as appropriate.')


def dataset_view():
    st.title('Dataset')
    st.write('Browse the reference annotations. Expand a row to see the full email, labels and supporting evidence.')
    st.caption('These are scenario reference labels, not model predictions. Independent semantic review remains pending.')
    emails=workspace.emails
    if not emails:
        st.info('No annotated emails are available.')
        return
    page_size=20
    page_count=(len(emails)+page_size-1)//page_size
    page_key='dataset_page'
    st.session_state[page_key]=max(1,min(int(st.session_state.get(page_key,1)),page_count))

    def move_page(change):
        st.session_state[page_key]=max(1,min(st.session_state[page_key]+change,page_count))

    previous,jump,next_page=st.columns([1,2,1],vertical_alignment='bottom')
    previous.button('Previous',key='dataset_previous',on_click=move_page,args=(-1,),disabled=st.session_state[page_key]==1,width='stretch')
    page=jump.number_input('Page',min_value=1,max_value=page_count,step=1,key=page_key)
    next_page.button('Next',key='dataset_next',on_click=move_page,args=(1,),disabled=page==page_count,width='stretch')
    start=(page-1)*page_size
    st.caption(f'Showing {start+1:,}–{min(start+page_size,len(emails)):,} of {len(emails):,} emails · Page {page} of {page_count} · 20 per page')
    st.markdown('''<style>
    .st-key-dataset_records [data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] {min-width:0;overflow:hidden;flex:1}
    .st-key-dataset_records [data-testid="stExpander"] summary p {white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    </style>''',unsafe_allow_html=True)
    with st.container(key='dataset_records'):
        for email in emails[start:start+page_size]:
            record=workspace.records[email.email_id]
            entry=workspace.entries[email.email_id]
            tags=' · '.join(LABELS[c] for c in record['labels']) or 'No demand'
            summary=f"{email.email_id} · {entry['language'].upper()} · {entry['split'].title()} · {tags} · {' '.join(email.subject.split())}"
            summary=re.sub(r'([\\`*_{}\[\]()#+.!|>~-])',r'\\\1',summary)
            with st.expander(summary,expanded=False):
                st.text(email.subject)
                st.caption(f"Email: {email.email_id} · Customer: {email.customer_id} · Date: {email.date} · Language: {entry['language'].upper()} · Split: {entry['split']} · Status: {record['status']}")
                st.write('**Reference labels:** '+tags)
                st.code(email.body,language=None,wrap_lines=True)
                st.markdown('**Reference evidence**')
                for evidence in record['evidence']:
                    st.caption(f"{LABELS[evidence['category']]} · characters {evidence['start']}–{evidence['end']}")
                    st.code(evidence['text'],language=None,wrap_lines=True)
                if not record['evidence']:
                    st.caption('No reference evidence recorded.')
                if record.get('notes'):
                    st.markdown('**Annotation notes**')
                    st.text(record['notes'])


def rule_tuning():
    st.subheader('Rules tuning')
    st.caption('Edit one category at a time. Patterns are case-insensitive Python regular expressions, one per line. A negation blocks that category for the matched sentence. Rules require no training.')
    category=st.selectbox('Category',CATEGORIES,format_func=lambda c:LABELS[c])
    spec=settings['rules']['categories'][category]
    with st.form('rule_editor_'+category):
        patterns=st.text_area('Intent patterns','\n'.join(spec['patterns']),height=180)
        negations=st.text_area('Negation / exclusion patterns','\n'.join(spec['negations']),height=120)
        if st.form_submit_button('Save rule strategy'):
            updated=deepcopy(settings)
            updated['rules']['categories'][category]={'patterns':[p.strip() for p in patterns.splitlines() if p.strip()], 'negations':[p.strip() for p in negations.splitlines() if p.strip()]}
            try:
                persist(updated)
            except ValueError as exc:
                st.error(str(exc))
    with st.expander('Product aliases used for explicit field extraction in all methods'):
        aliases=st.text_area('Product aliases JSON',json.dumps(settings['rules']['products'],ensure_ascii=False,indent=2),height=140)
        if st.button('Save aliases'):
            try:
                updated=deepcopy(settings);updated['rules']['products']=json.loads(aliases);persist(updated)
            except ValueError as exc:
                st.error(str(exc))
    st.caption('Business evidence takes precedence over incidental junk matches. Regular and junk are exclusive dispositions. With no intent rule hit, the rules baseline uses regular as its default disposition; its selected source sentence is a fallback, not proof of semantic correctness.')


def classifier_tuning():
    st.subheader('TF-IDF classifier tuning')
    st.write('Supervised classification: TF-IDF represents the whole current email. Ten logistic classifiers predict its intents; a separate sentence model locates evidence. Only training examples fit weights; validation selects settings. This is not clustering.')
    cfg=settings['tfidf']['training']
    try:
        meta=workspace.model(settings)['metadata']
        st.success(f"Trained · {len(meta['train_ids'])} emails · {meta['sentence_count']} sentences · {meta['feature_count']:,} features · {meta['training_seconds']:.3f}s")
        with st.expander('Inspect learned feature weights'):
            chosen=st.selectbox('Learned category',CATEGORIES,format_func=lambda c:LABELS[c])
            model=workspace.model(settings)
            names=model['vectorizer'].get_feature_names_out()
            weights=model['classifier'].estimators_[CATEGORIES.index(chosen)].coef_[0]
            indices=weights.argsort()[-12:][::-1]
            st.dataframe([{'Feature':names[i],'Weight':float(weights[i])} for i in indices],hide_index=True,width='stretch')
            st.caption('Positive weights raise this label’s score. TF-IDF input and the intercept also affect the final probability; a single feature is not a decision rule.')

    except ValueError as exc:
        st.warning(str(exc))
    with st.form('training_parameters'):
        a,b,c=st.columns(3)
        strength=a.number_input('C · inverse regularization',min_value=0.001,max_value=1000.0,value=float(cfg['C']),help='Lower C shrinks weights more strongly; higher C fits training labels more closely.')
        word=b.selectbox('Word n-grams up to',[1,2,3],index=cfg['word_max_ngram']-1)
        weight=c.selectbox('Class weights',['balanced','none'],index=0 if cfg['class_weight']=='balanced' else 1)
        char_min=a.number_input('Character n-gram minimum',min_value=1,max_value=6,value=cfg['char_min_ngram'])
        char_max=b.number_input('Character n-gram maximum',min_value=1,max_value=6,value=cfg['char_max_ngram'])
        min_df=c.number_input('Minimum email frequency',min_value=1,max_value=50,value=cfg['min_df'])
        words=a.number_input('Maximum word features',min_value=100,max_value=200000,value=cfg['word_max_features'],step=100)
        char_weight=c.number_input('Character feature weight',min_value=0.1,max_value=10.0,value=float(cfg.get('char_weight',1.0)),step=0.25,help='Relative strength of character features compared with word features.')
        chars=b.number_input('Maximum character features',min_value=100,max_value=200000,value=cfg['char_max_features'],step=100)
        if st.form_submit_button('Save parameters and retrain',type='primary'):
            updated=deepcopy(settings)
            updated['tfidf']['training']=dict(C=strength,word_max_ngram=word,char_min_ngram=char_min,char_max_ngram=char_max,min_df=min_df,word_max_features=words,char_max_features=chars,class_weight=None if weight=='none' else weight,char_weight=char_weight)
            try:
                with st.spinner('Fitting vocabulary, IDF and logistic weights on training data only…'):
                    updated,meta=workspace.train(updated)
                st.session_state['notice']=f"Training completed in {meta['training_seconds']:.3f}s. Run the benchmark to compare validation metrics."
                st.rerun()
            except (ValueError,OSError) as exc:
                st.error(str(exc))
    st.markdown('#### Decision thresholds · no retraining')
    st.caption('A lower threshold usually recovers more labels at the cost of more false positives. These are model scores, not calibrated guarantees. Cached email scores can be reused immediately.')
    with st.form('threshold_parameters'):
        columns=st.columns(2); thresholds={}
        for i,category in enumerate(CATEGORIES):
            thresholds[category]=columns[i%2].slider(LABELS[category],0.01,0.99,float(settings['tfidf']['thresholds'][category]),0.01,key='threshold_'+category)
        if st.form_submit_button('Apply thresholds and rescore validation'):
            updated=deepcopy(settings);updated['tfidf']['thresholds']=thresholds
            workspace.save_settings(updated)
            run=run_benchmark(updated,'validation',methods=('tfidf',))
            st.session_state['notice']='Thresholds saved and validation rescored. Only TF-IDF was rescored. No vocabulary or weights were retrained; other method results were retained.'
            st.rerun()

    if st.button('Select per-category thresholds on validation'):
        with st.spinner('Searching validation thresholds with fixed model weights…'):
            updated,report=workspace.tune_thresholds(settings)
            workspace.save_settings(updated)
            run_benchmark(updated,'validation',methods=('tfidf',))
        st.session_state['notice']=f"Threshold search: validation macro-F1 {report['before'][0]:.1%} → {report['after'][0]:.1%}, {report['elapsed_seconds']:.3f}s. No training performed."
        st.rerun()


def gemini_tuning():
    st.subheader('Gemini tuning')
    st.caption('Prompt changes alter inference instructions, not model weights. Numbered evidence and output validation remain enforced by the application. Email content is treated as untrusted input.')
    cfg=settings['gemini']
    with st.form('gemini_parameters'):
        model=st.text_input('Gemini model',cfg['model'])
        a,b=st.columns(2)
        temperature=a.slider('Temperature',0.0,2.0,float(cfg['temperature']),0.1)
        batch=b.number_input('Emails per API request',min_value=1,max_value=20,value=cfg['batch_size'])
        prompt=st.text_area('Classification instructions',cfg['prompt'],height=420)
        if st.form_submit_button('Save Gemini configuration'):
            updated=deepcopy(settings);updated['gemini'].update(model=model,temperature=temperature,batch_size=batch,prompt=prompt)
            try:
                persist(updated)
            except ValueError as exc:
                st.error(str(exc))
    if st.button('Restore default category instructions'):
        updated=deepcopy(settings);updated['gemini']['prompt']=PROMPT;persist(updated)
    st.caption('Credentials stay in the environment. API calls transmit selected email text to the configured provider. Failed requests remain visibly failed and never become regular or junk predictions.')


def run_history():
    st.subheader('Validation experiment history')
    runs=workspace.history();rows=workspace.leaderboard(runs)
    if not rows:
        st.info('Complete a validation run to compare configurations.')
        return
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    st.caption('Ranked by validation macro-F1, then micro-F1. Complete validation coverage and matching dataset/reference identities are required. Test scores do not participate in selection.')
    best={method:next((r for r in rows if r['method']==method),None) for method in METHODS}
    if st.button('Use best validation configuration for each method'):
        updated=deepcopy(settings)
        for method,row in best.items():
            if row:
                source=next(r for r in runs if r['run_id']==row['run_id'])['configuration']
                updated[method]=deepcopy(source[method])
        persist(updated)
    with st.expander('Export the current configuration'):
        st.json(settings)
        st.download_button('Download settings JSON',json.dumps(settings,ensure_ascii=False,indent=2),'workbench-settings.json','application/json')


def live_run():
    st.title('Live Run')
    st.write('Enter an unseen customer email. All three methods use the saved tuning settings from the dataset workspace.')
    previous=st.session_state.get('live_result')
    draft=st.session_state.get('live_draft',previous['email_inputs'][0] if previous else {})
    for field,default in (('customer_id','LIVE-CUSTOMER'),('subject',''),('body','')):
        key='live_input_'+field
        if key not in st.session_state:st.session_state[key]=draft.get(field,default)
    with st.form('live_input'):
        a,b=st.columns([1,3])
        customer=a.text_input('Customer ID',key='live_input_customer_id')
        subject=b.text_input('Subject (optional)',key='live_input_subject',placeholder='For example: Product evaluation and pricing')
        body=st.text_area('Email body',key='live_input_body',height=200,placeholder='Paste or write an English or Chinese customer email here…')
        buttons=st.columns(4)
        submitted=buttons[0].form_submit_button('Run',type='primary',help='Run all three methods')
        chosen=None
        for column,method in zip(buttons[1:],METHODS):
            if column.form_submit_button('Run '+NAMES[method]):chosen=method
    if submitted or chosen:
        st.session_state['live_draft']=dict(customer_id=customer,subject=subject,body=body)
        if not body.strip() or not customer.strip():
            st.error('Enter a customer ID and email body.')
        else:
            previous=st.session_state.get('live_result')
            original=previous['email_inputs'][0] if previous else None
            normalized_subject=subject.strip() or 'Live customer email'
            unchanged=original and all(original[k]==v for k,v in dict(customer_id=customer,subject=normalized_subject,body=body).items())
            email=Email(**original) if unchanged else Email('LIVE-'+uuid4().hex[:8],customer,date.today().isoformat(),normalized_subject,body)
            bar=st.progress(0.0,text='Analyzing the email')
            result=workspace.live([email],settings,methods=(chosen,) if chosen else METHODS,progress=lambda f,t:bar.progress(f,text=t))
            bar.empty();st.session_state['live_result']=merge_live_results(previous,result)
    result=st.session_state.get('live_result')
    if not result:
        st.caption('No reference annotation is available for live input, so this page shows predictions and evidence rather than accuracy scores.')
        return
    email=Email(**result['email_inputs'][0])
    st.subheader(email.subject)
    st.code(email.body,language=None,wrap_lines=True)
    for col,method in zip(st.columns(3),METHODS):
        with col:
            st.markdown('### '+NAMES[method])
            if method not in result['methods']:
                st.info('Not run for this email yet.')
                continue
            source_settings=result.get('method_configurations',{}).get(method,result['configuration'])
            if method_signature(source_settings,method)!=method_signature(settings,method):
                st.warning('This result uses earlier settings. Rerun this method to update it.')
            findings_view(result['methods'][method],email)
            st.caption(f"{result['methods'][method]['elapsed_seconds']:.3f}s")
    st.download_button('Export live analysis JSON',json.dumps(result,ensure_ascii=False,indent=2),'customerpulse-live.json','application/json')
    st.caption('Disagreement highlights cases to inspect. It does not establish which method is correct without a reference label.')

st.sidebar.title('CustomerPulse')
page=st.sidebar.radio('Workspace',['Run on existing dataset','Live Run','Dataset'])
st.sidebar.caption(f'{len(workspace.emails):,} carbon-materials emails · English + Chinese · {len(CATEGORIES)} categories')
st.sidebar.write('**Train / validation / test**\n\n' + ' / '.join(str(len(workspace.select(s))) for s in ('train','validation','test')) + ' · 6:3:1')
st.sidebar.caption('Brake pads · Recarburizers · Metal smelting · Specialty materials · Drilling · Foundry')
st.sidebar.caption('Customer and scenario groups stay within one split. All active data belongs to this project.')
if notice:=st.session_state.pop('notice',None):
    st.success(notice)
try:
    if page=='Live Run':
        live_run()
    elif page=='Dataset':
        dataset_view()
    else:
        st.title('Run on existing dataset')
        section=st.radio('Section',['Dashboard','Rules tuning','TF-IDF tuning','Gemini tuning','Experiment history'],horizontal=True,label_visibility='collapsed')
        {'Dashboard':dashboard,'Rules tuning':rule_tuning,'TF-IDF tuning':classifier_tuning,'Gemini tuning':gemini_tuning,'Experiment history':run_history}[section]()
except (ValueError,OSError,ImportError) as exc:
    st.error(str(exc))
