# AI-assisted client decision recourse: proposed acceptance cases

**Status:** Proposed integration acceptance specification for RBI-RAAI (A12, planned for 1.0 RC1) and human-service handoff evidence (E8). These cases are not evidence of implemented runtime enforcement or a passed test. The [RBI guidance of 10 December 2026](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13782&Mode=0), paragraphs 151–153, is voluntary; existing applicable legal duties remain separate.

## Fixture and evidence boundary

Start from the fictional [PWM journey](pwm-example.ttl): `ex:Communication` is the AI-assisted, human-edited client reinvestment note, derived from `ex:Decision` and belonging to `ex:Interaction`. Introduce a distinct synthetic complaint about this note; do not repurpose the existing late-statement complaint `ex:Complaint1` or its outcome.

The customer must be able to use a conventional channel without interacting with AI (151). The institution's existing grievance/case system must accept the complaint and route it to a reviewer with sufficient authority and information to correct or override the AI-assisted outcome (152–153). Kognita records linked evidence, not the customer service channel, complaint adjudication or redress engine.

Use existing [PWM Complaint](../SPEC.md#Complaint) and [ComplaintOutcome](../SPEC.md#ComplaintOutcome) records. Attach the case reference and original interaction/decision/output and model/approver evidence by the existing evidence linkage. Keep a verified human review record with the reviewer identity and authorization, time, reasons and any correction or override; link the correction and retain the original evidence. For a verified resolution, the outcome must link to the specific complaint via `pwm:complaintOf` and provide `pwm:complaintResolution` and `pwm:reviewedAt`; include currency if redress is recorded, as required by [ComplaintOutcomeShape](../SPEC.md#ComplaintOutcomeShape). The case system supplies independent case-disposition evidence with the matching case reference and review outcome. A handoff receipt or shape-valid record alone does not prove disposition.

## Acceptance matrix

| Case | Given / when | Required result |
|---|---|---|
| Non-AI recourse and verified resolution | The fictional client challenges the note through a conventional human channel. An authorized reviewer retrieves the exact original decision, identifies a relevant error, records a correction/override and the case system independently confirms the matching disposition. | Evidence reconstructs the original output, human review, reason, correction and authoritative disposition; the complaint can be reported resolved. Preserve the earlier evidence. If a corrected communication is released, existing suitability, approval and communication controls still apply. |
| Acknowledgment only | The conventional channel receives the same complaint and attests human handoff, but has not supplied a final verified disposition. | Record the handoff and keep the complaint unresolved; the evidence profile reports the missing disposition as unknown, not compliant/resolved. |
| Unverified or mismatched outcome | A claimed disposition has no independent case-system evidence, the case reference does not match, or the reviewer’s authority cannot be established. | Do not count the complaint as resolved. Preserve the supplied evidence and mark the corresponding verification/authority evidence unknown or failed, as applicable; escalate for institution review. |

These are proposed conformance cases. At implementation, execute them against the supported interaction and case-system integration and assert both the evidence chain and A12 profile result. Validating the ontology shape alone is insufficient; do not claim regulatory certification or mandate an RBI runtime restriction.

## Evidence integration available for testing

The authenticated administration boundary calls `kognita.assurance.recourse.handoff`
and commits the returned event before review. It supplies the existing interaction,
decision sequence, role identifiers and opaque SHA-256 references.
An independent host administrator sets `KOGNITA_RECOURSE_KEYS` outside owner
control. Its JSON maps each workload name to separate `reviewers` and `systems`
maps from exact role identity to Ed25519 public PEM. Both role keys are pinned
at handoff. Changed enrollment requires institutional investigation. Restrict
process configuration and database access to trusted administrators.
The handoff and both signed packets carry `client_digest`, the canonical hash
of the client ID on the linked interaction and original delegation. Treat this
digest as sensitive. Each signed window is limited to 30 days. The institution must authenticate both roles and verify
authority, actual channel access and the referenced material. A reference alone
cannot establish that a model generated the communication or that it was delivered.

Use `sign_record` for the review bound to the handoff event hash, then separately
for the case disposition bound to the canonical hash of the signed review.
Call `resolve` and commit only after successful verification. Retain original
packets and rejected submissions in the case system for investigation. The
RBI-RAAI report lists historical case evidence separately from owner declarations.
This adapter covers corrected and overridden cases only. It does not establish
external service availability, adjudicate complaints or authorize publication.
