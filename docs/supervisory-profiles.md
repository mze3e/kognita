# Point-in-time supervisory evidence

Use `kognita assurance conformance --db <database> --agent <name> --profile ESMA --as-of <UTC-timestamp>`
or select `RBI-RAAI`. A hash of the theme mapping identifies the profile
revision. These reports add no runtime restrictions.

A gap means that the relevant evidence is missing. The accountable owner
can use `record_boundary` from `kognita.assurance.reports` through the
authenticated administration boundary to cite an external source or record
a non-applicability decision and its rationale. The record binds the active
deployment and mapping revision. External records never count as verified
control evidence. A manifest or component record supports only its named
control, even where a broader theme includes it.

The ESMA report distinguishes staff training, suitability, claims, bias
evaluation, provider oversight and human review. The voluntary RBI report
distinguishes materiality, human involvement, provider oversight, authority,
customer transparency, grievance handling and outcomes. A reference to
a case is insufficient to claim resolution. The RBI report includes a
`grievances` list. The host records a handoff through
`kognita.assurance.recourse.handoff`. Its status is `unknown` until
`resolve` records a matching independent human review and case-system
disposition. At that point the report shows `verified` with the handoff
and disposition evidence sequences. Earlier snapshots retain the earlier
status. The institution operates the actual service channel and case
system and retains the source packets. A case status alone does not
establish compliance with a supervisory theme.

Owner references include an assessment instant and an exclusive review
deadline. The default window is 90 days from assessment, capped at 366
days by engineering policy. Expired and undated records produce gaps.
This also applies to non-applicability decisions.

The [ESMA announcement](https://www.esma.europa.eu/press-news/esma-news/esma-and-national-authorities-examine-use-ai-investment-services)
describes a 2027 supervisory exercise under existing MiFID II requirements.
The report separates safeguards against misleading output from bias review.

Selected paragraphs of the [RBI guidance](https://rbi.org.in/Scripts/NotificationUser.aspx?Id=13782&Mode=0)
inform the voluntary profile. The institution assesses applicability.

| Theme | Paragraphs |
| --- | --- |
| Materiality and proportionate intervention | 35 to 43 |
| External provider assessment | 83 to 84 |
| Agent authority and human approval | 138 to 141 |
| Reconstructing actions and independent suspension | 142 |
| Customer notice and explanation | 147 to 150 |
| Human assistance and conventional channels | 151 |
| Review authority and correction | 152 |
| Existing grievance mechanisms | 153 |
