import json
import os
import re
import hashlib
from datetime import date
from pathlib import Path
import streamlit as st
from customerpulse.data_io import ROOT, load_customers, load_emails
from customerpulse import Analyzer, AnalysisConfig, ModelError, export_result
from customerpulse.extraction import load_rules
from customerpulse.schemas import CATEGORIES
from customerpulse.summarization import describe

st.set_page_config(page_title="CustomerPulse", page_icon="✉️", layout="wide")
st.title("CustomerPulse")
st.caption("Customer needs, grounded in email evidence · Rules, TF-IDF and configurable language models")
with st.sidebar:
    st.header("Data & filters")
    upload = st.file_uploader("Upload email JSONL", type=["jsonl"], help="Required fields: email_id, customer_id, date, subject, body.")
    sample = st.radio('Built-in dataset', ['Original sample (30 emails)', 'Bilingual sample (300 emails)', 'External Kaggle sample (100 emails)', 'Enron intent excerpts (60 emails)'], disabled=upload is not None)
try:
    emails = load_emails(upload.getvalue() if upload else ROOT / ('data/external/enron/emails.jsonl' if sample.startswith('Enron') else 'data/external/kaggle/emails.jsonl' if sample.startswith('External') else 'data/research/emails.jsonl' if sample.startswith('Bilingual') else 'data/sample/emails.jsonl'))
except ValueError as exc:
    st.error(str(exc))
    st.stop()
names = {c["customer_id"]: c["name"] for c in load_customers()} if not upload else {}
with st.sidebar:
    ids = sorted({e.customer_id for e in emails})
    chosen = st.multiselect("Customers", ids, default=ids, format_func=lambda k: names.get(k, k))
    dates = sorted(e.date for e in emails)
    start = st.date_input("From", date.fromisoformat(dates[0]))
    end = st.date_input("Through", date.fromisoformat(dates[-1]))
    st.caption("Rules and TF-IDF run locally. LLM analysis sends selected email text to the configured provider only when you click Run. Dates filter analysis and downloads.")
if start > end:
    st.error("From must be on or before Through.")
    st.stop()
with st.sidebar:
    uploaded_config = st.file_uploader('Import configuration JSON', type=['json'])
    try:
        imported = AnalysisConfig.from_dict(json.loads(uploaded_config.getvalue())) if uploaded_config else None
    except (ValueError, TypeError) as exc:
        st.error(str(exc)); st.stop()
    options = ['Rules', 'TF-IDF classifier', 'Gemini', 'Qwen / compatible endpoint']
    default_method = ('Rules' if not imported or imported.method == 'rules' else 'TF-IDF classifier' if imported.method == 'tfidf'
                      else 'Qwen / compatible endpoint' if (imported.llm or {}).get('provider') == 'openai-compatible' else 'Gemini')
    config_key = hashlib.sha256(uploaded_config.getvalue()).hexdigest() if uploaded_config else 'default'
    method_label = st.selectbox('Analysis method', options, index=options.index(default_method), key='method-'+config_key)
    st.caption('Local rules, word/character TF-IDF, or evidence-constrained language model extraction.')
method = {'Rules':'rules','TF-IDF classifier':'tfidf'}.get(method_label, 'llm')
llm_settings = None
if method == 'llm':
    with st.sidebar:
        provider = 'gemini' if method_label == 'Gemini' else 'openai-compatible'
        supplied = imported.llm if imported and imported.llm and imported.llm.get('provider', 'gemini') == provider else {}
        llm_model = st.text_input('Model name', value=supplied.get('model', 'gemini-3.5-flash-lite' if provider == 'gemini' else 'Qwen/Qwen3-8B'), key='model-'+provider+config_key)
        key_env = st.text_input('API key environment variable', value=supplied.get('api_key_env', 'GEMINI_API_KEY' if provider == 'gemini' else 'QWEN_API_KEY'), key='env-'+provider+config_key)
        llm_settings = dict(provider=provider, model=llm_model, api_key_env=key_env,
                            batch_size=supplied.get('batch_size', 5), timeout_seconds=supplied.get('timeout_seconds', 60))
        if provider != 'gemini':
            llm_settings['base_url'] = st.text_input('Compatible API base URL', value=supplied.get('base_url', 'http://127.0.0.1:8000/v1'), key='url-'+config_key)
        st.caption('Keys are read from the server environment and are never included in downloads.')
threshold = None
rules = load_rules()
with st.sidebar.expander('Analysis configuration'):
    if imported:
        rules = load_rules(imported.rules)
        if imported.product_aliases is not None:
            rules['products'] = imported.product_aliases
    aliases = st.text_area('Product aliases (JSON)', value=json.dumps(rules['products'], ensure_ascii=False, indent=2),
                           help='Map canonical product names to lists of English or Chinese aliases.', key='aliases-'+config_key)
    try:
        rules['products'] = json.loads(aliases)
        rules = load_rules(rules)
    except (ValueError, TypeError) as exc:
        st.error(str(exc)); st.stop()
    for category in CATEGORIES:
        phrases = st.text_area(category.replace('_', ' ').title() + ' — additional phrases',
                               help='One literal phrase per line. Affects Rules mode; the exported configuration retains existing patterns.')
        rules['categories'][category]['patterns'].extend(re.escape(line.strip()) for line in phrases.splitlines() if line.strip())
    if st.checkbox('Override classifier threshold', value=imported is not None and imported.threshold is not None, key='override-'+config_key):
        threshold = st.slider('Decision threshold', 0.05, 0.95, float(imported.threshold if imported and imported.threshold else 0.5), 0.05, key='threshold-'+config_key)
    st.caption('Imported configuration initializes the controls; the sidebar values are used. Threshold changes affect this analysis only; saved models and benchmark results remain unchanged.')
    settings = AnalysisConfig(method=method, rules=rules, threshold=threshold, llm=llm_settings).to_dict()
    st.download_button('Download configuration', json.dumps(settings, ensure_ascii=False, indent=2), 'configuration.json', 'application/json')
model_path = Path(os.environ.get('CUSTOMERPULSE_MODEL', str(ROOT / 'artifacts/model/model.joblib')))
try:
    config = AnalysisConfig(method=method, rules=rules, model_path=model_path, threshold=threshold, llm=llm_settings)
    engine = Analyzer(config)
    if method == 'llm':
        signature = hashlib.sha256(json.dumps(dict(settings=settings, chosen=chosen,
            start=start.isoformat(), end=end.isoformat(), emails=[e.__dict__ for e in emails]), sort_keys=True).encode()).hexdigest()
        st.info(f"Selected email content will be sent to {llm_settings['provider']} using {llm_settings['model']}.")
        if st.button('Run language model analysis', type='primary'):
            with st.spinner('Extracting and validating evidence...'):
                st.session_state['llm_result'] = (signature, engine.analyze(emails, customer_ids=chosen,
                    start_date=start.isoformat(), end_date=end.isoformat()), None)
                st.session_state['llm_result'] = (*st.session_state['llm_result'][:2], engine.llm_engine.last_run)
        cached = st.session_state.get('llm_result')
        if not cached or cached[0] != signature:
            st.info('Click Run after setting the dataset, filters and model.'); st.stop()
        result = cached[1]
        st.caption(f"Completed in {cached[2]['elapsed_seconds']} seconds. Results are reused until settings or input change.")
    else:
        result = engine.analyze(emails, customer_ids=chosen, start_date=start.isoformat(), end_date=end.isoformat())
except ModelError as exc:
    st.warning(str(exc)); st.info("Select Rules to continue or supply a compatible trained model."); st.stop()
except (ValueError, ImportError) as exc:
    st.error(str(exc)); st.stop()
selected, findings = result["emails"], result["findings"]
st.download_button("Download filtered analysis", json.dumps(export_result(result), indent=2), "customerpulse-analysis.json", "application/json")
if not selected:
    st.info("No emails match these filters. Select a customer or widen the date range.")
    st.stop()
overview, insights, explorer = st.tabs(["Overview", "Customer Insights", "Email Explorer"])
with overview:
    columns = st.columns(2)
    columns[0].metric("Emails", len(selected))
    columns[1].metric("Customers", len({e.customer_id for e in selected}))
    st.subheader("Emails with identified needs")
    counts = {c.replace("_", " ").title(): len({f.email_id for f in findings if f.category == c}) for c in CATEGORIES}
    for col, (label, count) in zip(st.columns(3), counts.items()):
        col.metric(label, count)
    st.bar_chart(counts)
    st.caption("An email may contain several needs. Counts are not mutually exclusive.")
with insights:
    for summary in result["summaries"]:
        st.subheader(names.get(summary.customer_id, summary.customer_id))
        for category, items in summary.sections.items():
            st.markdown(f"**{category.replace('_', ' ').title()}**")
            if not items:
                st.caption("Not mentioned in the selected emails.")
            for finding in items:
                st.write(describe(finding))
                with st.expander(f"Evidence · {finding.email_id} · {finding.date} · {category}"):
                    st.text(finding.evidence)
                    st.caption(f"Original body characters {finding.start}–{finding.end} (end excluded)")
with explorer:
    query = st.text_input("Find text in subject or body")
    matches = [e for e in selected if query.casefold() in (e.subject + " " + e.body).casefold()]
    st.caption("Text search filters this email list only; downloads use the sidebar filters.")
    if not matches:
        st.info("No emails contain that text.")
    for email in matches:
        with st.expander(f"{email.email_id} · {names.get(email.customer_id, email.customer_id)} · {email.subject}"):
            st.caption(email.date)
            st.text(email.body)
            extracted = [f.to_dict() for f in findings if f.email_id == email.email_id]
            if extracted:
                st.json(extracted)
            else:
                st.caption(f"No explicit needs detected by the {method} method.")
