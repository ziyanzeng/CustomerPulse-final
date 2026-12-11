'use strict';
(() => {
  const corpus = JSON.parse(document.getElementById('corpus').textContent);
  const {validate, categories} = AnnotationCore;
  const $ = id => document.getElementById(id);
  const names = {product_interest:'Product interest', purchase_plan:'Purchase plan', follow_up:'Follow-up request', quote_request:'Quote request', order_placement:'Order placement', complaint:'Complaint', pricing_discussion:'Pricing discussion', sample_request:'Sample request', regular:'Regular', junk:'Junk'};
  const hints = {product_interest:'Current interest in learning about or evaluating a product', purchase_plan:'Explicit future purchase intent', follow_up:'Resume an existing discussion or chase an outstanding action; a first-contact courtesy reply is not follow-up', quote_request:'Request a first/new/revised quotation or price offer', pricing_discussion:'Discuss, negotiate or clarify an existing price or its terms', sample_request:'Request a new/additional/replacement sample; chasing an already requested sample is follow-up', order_placement:'Firm order placed or authorized now', complaint:'Current unresolved product or service grievance', regular:'Routine correspondence with no other intent; exclusive', junk:'Unsolicited spam, prize scams or credential theft; exclusive'};
  const stateNames = {unannotated:'Unannotated', draft:'Draft', review:'Needs review', complete:'Complete'};
  const key = 'customerpulse-annotations-business-v5-' + corpus.dataset.fingerprint;
  let doc = {schema_version:2, dataset:corpus.dataset, emails:corpus.emails, annotations:corpus.emails.map(e => ({email_id:e.email_id,status:'unannotated',labels:[],evidence:[],notes:'',no_need:false}))};
  let index = 0, dirtyWithoutBackup = false, storageOK = true;
  function notice(message) { $('notice').textContent = message; $('notice').hidden = !message; }
  try {
    const saved = localStorage.getItem(key);
    if (saved) { const parsed = JSON.parse(saved); parsed.emails = parsed.emails || corpus.emails; validate(parsed,corpus); doc = parsed; $('save-status').textContent = 'Restored progress from this browser'; }
    else $('save-status').textContent = 'No changes yet. Edits are saved automatically.';
  } catch (err) { storageOK = false; notice('Cannot read local storage: ' + err.message + '. Continue annotating and use JSON backups.'); $('save-status').textContent = 'Local storage unavailable'; }
  let records = new Map(doc.annotations.map(r => [r.email_id,r]));
  const currentEmail = () => corpus.emails[index];
  const current = () => records.get(currentEmail().email_id);
  function save() {
    dirtyWithoutBackup = true;
    try { localStorage.setItem(key,JSON.stringify({schema_version:doc.schema_version,dataset:doc.dataset,annotations:doc.annotations})); storageOK = true; $('save-status').textContent = 'Saved in this browser at ' + new Date().toLocaleTimeString(); }
    catch (err) { storageOK = false; $('save-status').textContent = 'Autosave failed. Export JSON.'; notice('Browser save failed: ' + err.message + '. Current edits remain on this page. Export a backup now.'); }
  }
  function selectCategory(row, cat) {
    row.no_need=false;
    if (['regular','junk'].includes(cat)) { row.labels=row.labels.filter(c=>c===cat);row.evidence=row.evidence.filter(e=>e.category===cat); }
    else { row.labels=row.labels.filter(c=>!['regular','junk'].includes(c));row.evidence=row.evidence.filter(e=>!['regular','junk'].includes(e.category)); }
    if (!row.labels.includes(cat)) row.labels.push(cat);
  }
  function edited() { current().status='draft'; save(); render(); }
  function filtered() {
    const q = $('search').value.trim().toUpperCase(), f = $('filter').value;
    return corpus.emails.map((e,i) => ({e,i})).filter(({e}) => e.email_id.includes(q) && (f === 'all' || (f === 'unfinished' ? ['unannotated','draft'].includes(records.get(e.email_id).status) : records.get(e.email_id).status === f)));
  }
  function element(tag, text, className) { const el = document.createElement(tag); if(text !== undefined) el.textContent=text; if(className) el.className=className; return el; }
  function renderList() {
    const done=doc.annotations.filter(r=>r.status==='complete').length, review=doc.annotations.filter(r=>r.status==='review').length;
    $('progress-label').textContent=`${done} / ${corpus.emails.length} Complete · ${review} Needs review`; $('progress').max=corpus.emails.length; $('progress').value=done;
    $('email-list').replaceChildren();
    const visible=filtered();
    if(!visible.length) $('email-list').append(element('p','No emails match these filters.'));
    for(const {e,i} of visible) {
      const b=element('button',undefined,'mail-item'+(i===index?' selected':'')); b.type='button';
      b.append(element('strong',e.email_id),element('span',stateNames[records.get(e.email_id).status],'state'),element('small',e.subject));
      b.setAttribute('aria-current',i===index?'true':'false'); b.addEventListener('click',()=>{index=i;notice('');render();}); $('email-list').append(b);
    }
  }
  function renderBody() {
    const e=currentEmail(), r=current(), active=$('active-category').value, chars=Array.from(e.body);
    $('body').replaceChildren(); let end=0;
    for(const s of corpus.segments[e.email_id]) {
      $('body').append(document.createTextNode(chars.slice(end,s.start).join('')));
      const ev=r.evidence.filter(v=>v.start===s.start && v.end===s.end);
      const b=element('button',s.text,'sentence'+(ev.length?' chosen':'')+(ev.some(v=>v.category===active)?' active':''));
      b.type='button'; b.setAttribute('aria-pressed',String(ev.some(v=>v.category===active))); b.title=`Toggle ${names[active]} evidence; characters ${s.start}–${s.end}`;
      b.addEventListener('click',()=>{
        const cat=$('active-category').value, row=current();
        const pos=row.evidence.findIndex(v=>v.category===cat && v.start===s.start && v.end===s.end);
        if(pos>=0) row.evidence.splice(pos,1);
        else { selectCategory(row,cat); row.evidence.push({category:cat,text:s.text,start:s.start,end:s.end}); }
        edited();
      });
      $('body').append(b); end=s.end;
    }
    $('body').append(document.createTextNode(chars.slice(end).join('')));
  }
  function render() {
    const e=currentEmail(),r=current(); renderList();
    $('email-id').textContent=e.email_id; $('record-status').textContent=stateNames[r.status]; $('subject').textContent=e.subject; $('metadata').textContent=`${e.customer_id} · ${e.date}`;
    $('position').textContent=`Email ${index+1} / ${corpus.emails.length}`;
    for(const cat of categories) $('label-'+cat).checked=r.labels.includes(cat);
    $('no-need').checked=r.no_need; $('notes').value=r.notes; renderBody();
    $('evidence-count').textContent=String(r.evidence.length); $('evidence').replaceChildren();
    if(!r.evidence.length) $('evidence').append(element('p','No evidence selected. Click sentences in the original body.','muted'));
    for(const [i,ev] of r.evidence.entries()) {
      const box=element('div',undefined,'evidence-item'), remove=element('button','Remove'); remove.type='button'; remove.setAttribute('aria-label',`Remove ${names[ev.category]} evidence at character ${ev.start}`);
      remove.addEventListener('click',()=>{current().evidence.splice(i,1);edited();});
      box.append(remove,element('strong',names[ev.category]),element('blockquote',ev.text),element('small',`Source characters [${ev.start}, ${ev.end})`)); $('evidence').append(box);
    }
  }
  $('active-category').replaceChildren();
  for(const cat of categories) { const option=element('option',names[cat]);option.value=cat;$('active-category').append(option); }
  for(const cat of categories) {
    const label=element('label',undefined,'label-card'), checkbox=document.createElement('input'); checkbox.type='checkbox'; checkbox.id='label-'+cat;
    label.append(checkbox,document.createTextNode(names[cat]),element('small',hints[cat])); $('labels').append(label);
    checkbox.addEventListener('change',()=>{
      const r=current(); if(checkbox.checked){selectCategory(r,cat);$('active-category').value=cat;}
      else {r.labels=r.labels.filter(c=>c!==cat);r.evidence=r.evidence.filter(ev=>ev.category!==cat);} edited();
    });
  }
  $('no-need').addEventListener('change',()=>{const r=current();r.no_need=$('no-need').checked;if(r.no_need){r.labels=[];r.evidence=[];}edited();});
  $('notes').addEventListener('input',()=>{const r=current();r.notes=$('notes').value;r.status='draft';save();renderList();$('record-status').textContent=stateNames[r.status];});
  $('active-category').addEventListener('change',renderBody);
  function move(direction) { const list=filtered().map(x=>x.i); if(!list.length)return; const pos=list.indexOf(index);index=pos<0?list[0]:list[(pos+direction+list.length)%list.length];notice('');render(); }
  $('prev').addEventListener('click',()=>move(-1)); $('next').addEventListener('click',()=>move(1));
  for(const id of ['search','filter']) $(id).addEventListener(id==='search'?'input':'change',()=>{const list=filtered();if(list.length&&!list.some(x=>x.i===index))index=list[0].i;render();});
  $('confirm-btn').addEventListener('click',()=>{
    const r=current(), old=r.status; r.status='complete';
    try { validate(doc,corpus); } catch(err) { r.status=old;notice(err.message);return; }
    save(); const visible=filtered().map(x=>x.i); const next=visible.find(i=>i>index); if(next!==undefined)index=next;else if(visible.length)index=visible[0];notice('');render();
    if(!storageOK)notice('Autosave failed. Export JSON before closing.');
  });
  $('review-btn').addEventListener('click',()=>{if(!current().notes.trim()){notice('Enter notes explaining the uncertainty first.');$('notes').focus();return;}current().status='review';save();render();});
  $('export-btn').addEventListener('click',()=>{
    try {validate(doc,corpus);const blob=new Blob([JSON.stringify({...doc,exported_at:new Date().toISOString()},null,2)+'\n'],{type:'application/json;charset=utf-8'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='customerpulse-annotations-'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dirtyWithoutBackup=false;notice('JSON backup generated. Keep the downloaded file to resume later.');} catch(err){notice('Export failed: '+err.message);}
  });
  $('import-btn').addEventListener('click',()=>$('import-file').click());
  $('import-file').addEventListener('change',async()=>{
    const file=$('import-file').files[0];if(!file)return;
    try {
      const imported=JSON.parse(await file.text()); validate(imported,corpus);
      if(doc.annotations.some(r=>r.status!=='unannotated')&&!window.confirm('Import will replace current progress. Export a backup first. Continue?'))return;
      doc=imported;records=new Map(doc.annotations.map(r=>[r.email_id,r]));save();render();notice(storageOK?'Imported and saved. Continue annotating.':'Imported; local save failed. Keep the JSON backup.');
    } catch(err){notice('Import failed; current progress is unchanged: '+err.message);} finally{$('import-file').value='';}
  });
  window.addEventListener('beforeunload',event=>{if(!storageOK&&dirtyWithoutBackup){event.preventDefault();event.returnValue='';}});
  $('version').textContent=corpus.dataset.version;render();
})();
