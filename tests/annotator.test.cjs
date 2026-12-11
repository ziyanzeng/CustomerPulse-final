const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM} = require('jsdom');
const core = require('../tools/annotator-core.js');
const html = fs.readFileSync(path.join(__dirname,'../tools/annotator.html'),'utf8');
const corpus = JSON.parse(html.match(/<script id="corpus" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const clone = v=>JSON.parse(JSON.stringify(v));
const blank = ()=>({schema_version:2,dataset:clone(corpus.dataset),emails:clone(corpus.emails),annotations:corpus.emails.map(e=>({email_id:e.email_id,status:'unannotated',labels:[],evidence:[],notes:'',no_need:false}))});
function environment(saved, fail=false) {
  let storage = saved, exported;
  const dom = new JSDOM(html,{url:'file:///offline/annotator.html',runScripts:'dangerously',beforeParse(w){
    Object.defineProperty(w,'localStorage',{value:{getItem(){return storage||null},setItem(k,v){if(fail)throw new Error('QuotaExceededError');storage=v}}});
    w.confirm=()=>true;
    w.URL.createObjectURL=b=>{exported=b;return 'blob:test'}; w.URL.revokeObjectURL=()=>{};
    w.HTMLAnchorElement.prototype.click=function(){};
  }});
  const d=dom.window.document;
  return {dom,d,read:()=>JSON.parse(storage),blob:()=>exported,click:id=>d.getElementById(id).click(),close:()=>dom.window.close()};
}
function input(env,id,value){const el=env.d.getElementById(id);el.value=value;el.dispatchEvent(new env.dom.window.Event(id==='filter'||id==='active-category'?'change':'input',{bubbles:true}));}

test('1800 embedded emails, no remote scripts/styles/images or fetch dependencies',()=>{
  assert.equal(corpus.emails.length,1800); assert.equal(core.validate(blank(),corpus).size,1800);
  assert(!/<(?:script|link|img)[^>]*(?:src|href)=/i.test(html));
  assert(!/\b(?:fetch|XMLHttpRequest|WebSocket)\s*\(/.test(html));
});
test('multi-label sentence, required evidence, save and reload',()=>{
  const e=environment();
  e.click('label-product_interest');e.click('confirm-btn');
  assert.match(e.d.getElementById('notice').textContent,/evidence/);
  const sentence=e.d.querySelector('.sentence');
  sentence.click();input(e,'active-category','follow_up');
  e.d.querySelector('.sentence').click();
  e.click('confirm-btn');const saved=e.read();
  assert.equal(saved.annotations[0].status,'complete');assert.equal(saved.annotations[0].evidence.length,2);
  const restored=environment(JSON.stringify(saved));assert.match(restored.d.getElementById('progress-label').textContent,/1 \/ 1800/);
  assert.deepEqual(restored.read(),saved);e.close();restored.close();
});
test('explicit negative differs from untouched; review needs notes; filtering and search',()=>{
  const e=environment(); e.click('label-regular');e.d.querySelector('.sentence').click();e.click('confirm-btn');
  assert.equal(e.read().annotations[0].status,'complete');assert.equal(e.read().annotations[1].status,'unannotated');
  e.click('review-btn');assert.match(e.d.getElementById('notice').textContent,/notes/);
  input(e,'notes','Needs further review');e.click('review-btn');
  assert.equal(e.read().annotations[1].status,'review');
  input(e,'filter','review');assert.equal(e.d.querySelectorAll('.mail-item').length,1);
  input(e,'filter','all');input(e,'search','CP300');assert.equal(e.d.getElementById('email-id').textContent,'CP300');
  e.close();
});
test('export/import continues exactly and malformed import preserves data',async()=>{
  const e=environment();e.click('label-regular');e.d.querySelector('.sentence').click();e.click('confirm-btn');e.click('export-btn');
  const text=await new Promise((resolve,reject)=>{const r=new e.dom.window.FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsText(e.blob());});
  const exported=JSON.parse(text), other=environment();
  assert.equal(exported.emails.length,1800); assert.equal(e.read().emails,undefined); core.validate(exported,corpus);
  const upload=async value=>{Object.defineProperty(other.d.getElementById('import-file'),'files',{configurable:true,value:[{text:async()=>value}]});other.d.getElementById('import-file').dispatchEvent(new other.dom.window.Event('change'));await new Promise(r=>setImmediate(r));};
  await upload(text); assert.deepEqual(other.read().annotations,exported.annotations);
  await upload('{broken');assert.match(other.d.getElementById('notice').textContent,/Import failed/);assert.deepEqual(other.read().annotations,exported.annotations);
  e.close();other.close();
});
test('import rejects version, duplicate IDs, changed original, incorrect Unicode offset',()=>{
  for(const mutate of [d=>d.dataset.version='old',d=>d.emails[1]=d.emails[0],d=>d.annotations[1]=d.annotations[0],d=>d.emails[0].body+='!',d=>d.annotations[0].status='complete']){
    const d=blank();mutate(d);assert.throws(()=>core.validate(d,corpus));
  }
  const d=blank(),i=corpus.emails.findIndex(e=>e.body.includes('✅')),s=corpus.segments[corpus.emails[i].email_id].find(s=>s.text.includes('✅'));
  Object.assign(d.annotations[i],{status:'complete',labels:['follow_up'],evidence:[{category:'follow_up',...s}]});
  core.validate(d,corpus);d.annotations[i].evidence[0].start++;assert.throws(()=>core.validate(d,corpus));
});
test('repeated sentences keep distinct offsets after emoji and newline',()=>{
  const e=corpus.emails.find(e=>{const s=corpus.segments[e.email_id];return new Set(s.map(v=>v.text)).size<s.length;}),spans=corpus.segments[e.email_id],s=spans.filter(s=>spans.filter(t=>t.text===s.text).length>1);
  assert.equal(s.length,2);assert.equal(s[0].text,s[1].text);assert.notEqual(s[0].start,s[1].start);
  for(const email of corpus.emails)for(const span of corpus.segments[email.email_id])assert.equal(Array.from(email.body).slice(span.start,span.end).join(''),span.text);
});
test('storage failure is visible, editing and JSON export still work',()=>{
  const e=environment(null,true);e.click('label-regular');
  assert.match(e.d.getElementById('save-status').textContent,/failed/);assert.match(e.d.getElementById('notice').textContent,/Export/);
  e.click('export-btn');assert(e.blob());e.close();
});
test('corrupt saved JSON shows feedback and does not crash the tool',()=>{
  const e=environment('{broken');assert.match(e.d.getElementById('notice').textContent,/Cannot read local storage/);assert.equal(e.d.getElementById('email-id').textContent,'CP001');e.close();
});

test('ten labels and exclusive regular or junk dispositions',()=>{const e=environment();e.click('label-product_interest');e.d.querySelector('.sentence').click();e.click('label-junk');assert.deepEqual(e.read().annotations[0].labels,['junk']);assert.equal(e.read().annotations[0].evidence.length,0);e.click('label-complaint');assert.deepEqual(e.read().annotations[0].labels,['complaint']);assert.equal(core.categories.length,10);e.close();});
