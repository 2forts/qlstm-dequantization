# Release checklist (private review)

- [ ] Confirm human authors, affiliations, ORCID identifiers and author contributions.
- [ ] Confirm code ownership and choose a license. If MIT is approved, fill in `LICENSE-MIT.template.txt`, rename to `LICENSE`, and remove the template. No license grant is currently asserted.
- [ ] Fill in `CITATION.cff.template` and rename to `CITATION.cff`; do not invent a DOI or paper citation.
- [ ] Review data redistribution rights before releasing any molecule-level evidence, even derived arrays. Raw and molecule-level files are excluded from the upload archive.
- [ ] Check target journal policy for public repositories, anonymous review, preprints and AI assistance. Disclose assistance as required.
- [ ] Run the tests and full reproduction in a separate environment, document deviations and update the audit.
- [ ] Decide if/when to publish manuscript PDF/source; these are intentionally separate from the upload archive until authorship is complete.
- [ ] Create a public release only after approval; archive the release in Zenodo, add the actual version DOI, and use that version in the manuscript availability statement.

- [ ] Verify the major-revision aggregate snapshot, exact private input and prediction archive hashes, and the reproducible commands in `research/major_revision/README.md`. Preserve checkpoints privately.
- [ ] Confirm the release is the one cited by the revised JCIM manuscript (including the five-seed study and alternative Tox21 split).
