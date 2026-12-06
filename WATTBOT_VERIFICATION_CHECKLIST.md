# WattBot Verification Checklist

- [ ] Identify the exact code path that produced the selected CSV.
- [ ] Replace absolute local paths with repository-relative or configurable paths.
- [ ] Ensure no blind prediction CSV is read as an input to generate the final CSV.
- [ ] Automate q157 and q306 from retrieved source evidence, or select a fully code-generated candidate.
- [ ] Run from a clean checkout on Panther.
- [ ] Compare row IDs, answer values, units, references, and evidence fields byte-for-byte or with an explicit normalized diff.
- [ ] Record model IDs, prompts/configuration, hardware, runtime, and API usage.
- [ ] Add `WRITEUP.md` only after the exact candidate is reproduced.
- [ ] Create and push the exact verification tag.
- [ ] Open the tag and `WRITEUP.md` in a private browser window.
- [ ] Post the submission card and repository link in the pinned Writeup Index thread.

Current blocker: the recorded `0.966` file is schema-valid, but the repository
log states that q157 and q306 were selected after source auditing and that the
verifier did not generate the blind submission. Treat the result as recorded
public evidence, not yet as a verified reproducible artifact.
