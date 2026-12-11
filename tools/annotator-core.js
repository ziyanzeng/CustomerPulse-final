/* Shared, DOM-free annotation validation. Offsets count Unicode code points. */
(function (root) {
  'use strict';
  const categories = ['product_interest', 'purchase_plan', 'follow_up', 'quote_request', 'order_placement', 'complaint', 'pricing_discussion', 'sample_request', 'regular', 'junk'];
  const statuses = ['unannotated', 'draft', 'review', 'complete'];
  const eq = (a, b) => JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
  function canonical(v) {
    if (Array.isArray(v)) return v.map(canonical);
    if (v && typeof v === 'object') return Object.fromEntries(Object.keys(v).sort().map(k => [k, canonical(v[k])]));
    return v;
  }
  function validate(doc, corpus) {
    const fail = message => { throw new Error(message); };
    if (!doc || doc.schema_version !== 2) fail('Unsupported annotation schema version.');
    if (!eq(doc.dataset, corpus.dataset)) fail('Dataset version or fingerprint does not match.');
    if (!Array.isArray(doc.emails) || doc.emails.length !== corpus.emails.length) fail('Email count does not match.');
    const originals = new Map(corpus.emails.map(e => [e.email_id, e]));
    const seenEmails = new Set();
    for (const email of doc.emails) {
      if (!email || seenEmails.has(email.email_id)) fail('Duplicate email ID or malformed email.');
      if (!eq(email, originals.get(email.email_id))) fail('Original email or metadata does not match: ' + email.email_id);
      seenEmails.add(email.email_id);
    }
    if (!Array.isArray(doc.annotations) || doc.annotations.length !== originals.size) fail('Annotation count does not match.');
    const rows = new Map();
    for (const r of doc.annotations) {
      if (!r || !originals.has(r.email_id) || rows.has(r.email_id)) fail('Unknown or duplicate annotation ID.');
      if (!statuses.includes(r.status) || !Array.isArray(r.labels) || new Set(r.labels).size !== r.labels.length || r.labels.some(c => !categories.includes(c))) fail('Invalid status or labels.');
      if (typeof r.notes !== 'string' || typeof r.no_need !== 'boolean' || !Array.isArray(r.evidence)) fail('Invalid notes, no-demand state, or evidence.');
      if (r.labels.some(c => ['regular','junk'].includes(c)) && r.labels.length !== 1) fail('Regular and junk are exclusive categories.');
      if (r.no_need && r.labels.length) fail('No demand conflicts with positive labels.');
      const supported = new Set(), spans = new Set();
      for (const ev of r.evidence) {
        if (!ev || !r.labels.includes(ev.category) || !Number.isInteger(ev.start) || !Number.isInteger(ev.end) || typeof ev.text !== 'string') fail('Invalid evidence fields.');
        const segments = corpus.segments[r.email_id];
        const key = [ev.category, ev.start, ev.end].join(':');
        if (!segments.some(s => s.start === ev.start && s.end === ev.end && s.text === ev.text) || spans.has(key)) fail('Evidence offsets or source text mismatch, or duplicate evidence.');
        if (Array.from(originals.get(r.email_id).body).slice(ev.start, ev.end).join('') !== ev.text) fail('Evidence Unicode offsets do not match.');
        supported.add(ev.category); spans.add(key);
      }
      if (r.status === 'complete' && ((!r.labels.length && !r.no_need) || r.labels.some(c => !supported.has(c)))) fail('Complete records require explicit no demand or evidence for every label.');
      if (r.status === 'review' && !r.notes.trim()) fail('Review records require notes.');
      if (r.status === 'unannotated' && (r.labels.length || r.evidence.length || r.no_need || r.notes)) fail('Unannotated records must not contain edits.');
      rows.set(r.email_id, r);
    }
    return rows;
  }
  const api = { categories, statuses, validate, eq };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AnnotationCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
