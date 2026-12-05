# Annotation guide

Open `tools/annotator.html` in Chrome. It embeds the versioned 300-email bilingual corpus and runs without a server or network. The interface is English; source emails remain in their original language.

1. Read the subject and full body. Mark current product interest, explicit purchase plans and follow-up requests; multiple labels are allowed.
2. Select a category, then click every supporting body sentence. A sentence may support multiple labels. Repeated sentences have different positions.
3. Select **No relevant need** when all categories are absent. An unfinished record is never a negative example.
4. For ambiguity, select **Needs review** and explain the uncertainty. A quote request alone is a follow-up, not a purchase commitment. Exclude cancelled, negated, historical and hypothetical unapproved needs.
5. Click **Confirm and next**. Positive labels require evidence. Filter the list by status or find an email ID.
6. Export JSON regularly. Browser autosave is convenient but may disappear when moving the file, changing browsers or clearing browser data. Import a backup to resume; import replaces the current document after validation.

Exports contain dataset identity, original emails, status, labels, evidence and notes. Evidence offsets use Unicode code points with an exclusive end, matching Python string slicing even for Chinese and emoji. Import rejects stale text, duplicate IDs, invalid evidence and incompatible versions. Partial exports are supported.

The completed release annotations are in `data/annotations/annotations.json`; the HTML initially has blank records on a fresh browser origin. Do not import `annotations.blank.json` over work without exporting a backup. No model predictions are shown by the tool.

The release used one sentence-evidence pass with ambiguous-case notes, followed by structural validation. Independent annotation, inter-rater agreement and real-business-mail adjudication have not been performed. Reference labels are suitable for this prototype's controlled comparison, not a claim of independent human verification.
