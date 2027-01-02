# Mounted relationship material and institutional standards

The MCP proxy records a digest and a length for the title, the text and the
client identifier of each authenticated, signature-verified relationship
submission. A policy denial can happen before an approval checkpoint exists.
The verified decision chain is checked at standards proposal, preview and
approval, so a refused draft counts too.

Digests cover letters and digits only, so case, spacing, accents, quotes and
punctuation do not matter. They are compared by field:

- The client identifier is refused in any field, also inside a longer value
  when it has three or more letters or digits.
- The text is refused in any field, also with words added before or after it,
  when it has twelve or more letters or digits. A shorter text is refused only
  as the whole content of a standard.
- The title is refused only as the whole content of a standard. A title such
  as "Meeting" may still be a standard id or an evidence reference.

A damaged digest record stops every new standard until it is investigated.
Treat digests as sensitive data. Short identifiers are guessable. Do not
export the ledger publicly.

This control cannot identify part of a text, an edited text, a paraphrase, historical
refusals without fingerprints or external vaults outside this deployment.
A non-match establishes no provenance. Keep automatic promotion disabled.
Require independent source review and the existing standards approvals.
