# Evidence for configured deployment approvals

Use the authenticated administration boundary. Only the registered human
owner may classify an agent with `configure_scope` or submit a `Packet`
with `record_packet` in `kognita.assurance.disclosures`. Supply external
references, never personal information or credentials. The administration
service must verify those external records and the identity of its caller.

A scope records the institution's classification. Set each jurisdiction
explicitly. Unknown applicability blocks approval once configured. An
unconfigured workload retains its existing policy. Every scope change
requires a new packet for any in-scope requirements.

For EU Article 50(2), list the provider output types. Reference external
marking and detection tests for each type or a documented exception.
Include a prohibited-use safety evaluation even for exceptions. Assessment
windows include their start and exclude their end.

For Australian APP 1.7 to 1.9, record the decision mode, information and
decision categories, and whether refusal or failure is included. Link each
category to the published notice and record its public reference and
version. Include the refusal or failure reference when applicable.

Bind a packet to the scope event sequence and exact candidate deployment
digest. A change of deployment, accountable owner or scope invalidates prior
evidence at approval. An emergency reduction in autonomy remains available.
`disclosure_report` reads the verified history at the requested instant and
lists missing or expired references. The institution decides legal scope,
publishes its policy and performs the tests. This report cannot certify them.

### Promotion and mixed decisions

For an autonomy increase pass the next level as `target_level` to
`candidate_digest`. For a pending standard use
`kognita.memory.standard_candidate_digest(session, proposal, actor_id=owner)`.
Neither preview approves deployment. Changing the candidate invalidates
the matching packet. The deployment gate checks chain integrity even
when no scope rows are returned. A failed integrity check stops approval.

For a mixed Australian scope map each decision category to
`solely_automated` or `substantial_direct` in `modes`. Provide the same
mapping and an aware `published_at` on the policy. The institution must
classify significant decisions and check its published notice against the
[OAIC guidance](https://www.oaic.gov.au/privacy/australian-privacy-principles/australian-privacy-principles-guidelines/chapter-1-app-1-open-and-transparent-management-of-personal-information).
Single-mode packets remain compatible with existing undated records.
A reference alone cannot verify publication or regulatory compliance.

The 366-day maximum for output test validity is an engineering safeguard.
Expiry blocks the next approval and appears in gap reports. It does not
stop an already running deployment. Operators must monitor expiry.
