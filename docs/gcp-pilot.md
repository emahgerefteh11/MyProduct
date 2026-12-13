# GCP billing pilot: first local acceptance

GCP fixture work can proceed while access to a live AWS account is pending. The prototype uses an injected reader and an in-memory accepted report per tenant, source and invoice month. No real BigQuery query, cloud account, role grant, cloud spend, hosted connection or authentication is included.

## Source and scope

Start with a [BigQuery Standard usage cost export](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery-tables/standard-usage) from one approved billing account and one explicit `invoice.month` (not the calendar month of `usage_start_time`). Compare the same net cost column on both the upload and connector paths. Google reports credits as a repeated field. Add the signed credits to each row exactly once without duplicating the original charge across credit rows. Retain tax, adjustment and rounding rows unless an explicit finance rule requires otherwise; separate billed-invoice reconciliation from matching two Atlas input paths.

The local adapter expects one UTF-8 CSV projection with headers `invoice.month, Cost, currency, service.description, AtlasGcpCostBasis`; optional Product/Platform/Environment use existing explicit importer mappings. `Cost` must be pre-netted; set `AtlasGcpCostBasis` to `net_with_credits` only when that is true. Use the same bytes for manual upload. Both routes retain the same explicit invoice-month metadata for single-month exports. The manual uploader can still produce an aggregate from mixed, missing or invalid months, but does not label it as an invoice-month snapshot. Usage coverage is recorded separately. A raw Standard export with a separate credits field is not this projection. The reader supplies an ordered positive integer revision for the scope; this is a local test contract, not a native BigQuery export version. A hosted reader still needs a stable snapshot and verified identity. Do not use an arbitrary per-row export timestamp as if it were a complete revision.

### Avoid double counting when grouping by labels

Do not use a sum across all expanded label keys as an invoice export. The same charge can appear under both `product` and `environment`. Use a control from the same account, invoice month, currency, document scope and credit treatment without expanding labels. For a breakdown, [group by the whole label map or a single selected key](https://docs.cloud.google.com/billing/docs/how-to/bq-examples#query_examples_with_labels); for the single-key query, keep the key filter in the left join so unlabeled charges are retained. Do not add different label-key views together.

Atlas reconciles the amounts in the imported rows, not the exported amounts against your invoice. With synthetic data, $90 usage and $10 tax should total $100; repeating the usage under two label keys totals $190 in Atlas even though the imported rows reconcile. An offsetting adjustment can hide the problem: if both the $90 usage and its −$90 adjustment are repeated, the final total still matches the $10 control while usage and adjustments are each doubled in **Services**. Compare signed components as well as net when the independent source allows it. Equal-looking rows can also be separate valid charges; check and correct the export query rather than removing rows based on amounts or labels.

## Native-shaped export rehearsal

`local_gcp_projection.cjs` projects one complete, decoded Standard-export-shaped snapshot to the same CSV contract. It requires the exact billed account and invoice month on every row, with one explicit currency. An empty `credits` array means none; missing or malformed credits fail instead of silently raising totals. Signed credit amounts are added to each original cost once using decimal arithmetic. Rows are not deduplicated or filtered by usage dates or cost type. Keep charge, tax, adjustment and rounding rows in scope. The resulting ordering is deterministic for identical content, but is not proof that a live export is complete or an indication of revision order. The optional `atlasProduct` field is an already-resolved internal ownership label, not a native Standard export field; unmapped rows stay unallocated.

The browser accepts this flattened projection, not raw nested BigQuery result JSON. No BigQuery API or live export was used.

## Verified with sample data

- $100 net: $70 Payments and $30 unallocated through both paths.
- Exact retry stays at $100 with the original acceptance time. A newer revision replaces it at $105 with $35 unallocated.
- Wrong month, mixed currencies and non-net inputs are rejected; a changed or older revision cannot replace the accepted result.
- Native-shaped samples include two credits on one charge, uncredited rows, tax, adjustment and rounding, plus September usage on the October invoice. Upload and connector agree at $100 on first pass and reordered retry, then $105 after correction. Wrong account or invalid credits leave the accepted report intact.

## Compare saved CSV invoice months

1. On the [Import billing page](https://emahgerefteh11.github.io/MyProduct/import.html), upload one invoice month at a time. You may select multiple non-overlapping parts of one delivery; saving them as one month requires confirming that they do not overlap. Upload a correction without any original files. Atlas does not infer row overlap or revision identity. Every row needs the same valid `invoice.month` and an explicit billing currency. Earlier usage dates do not change the invoice month.
2. In the validated preview, review warnings and select **Save invoice month**. Use a consistent label for the same billing account or export scope; use a different label for a different account or document scope. An upload that explicitly mixes native billing account IDs cannot be saved as one month, but Atlas never stores the raw account IDs in history. When every row supplies the same valid account ID, it saves an account match marker computed with a key unique to this browser and site. This blocks known different accounts under the same label. Files with omitted or redacted IDs still rely on the declared scope. For an unmarked cost column, say whether it includes credits only if you know. Do not call a source “after credits” if the mapped amount is gross and credits are in a separate column.
3. In **Compare Google Cloud invoices**, choose two months. The difference is only shown for the same named scope, currency, cost basis, and known credit treatment. Unknown or conflicting credit treatment still allows viewing totals, but not a delta.
4. Re-import a correction under the same scope and confirm the replacement. A same-total retry changes nothing. A correction never adds to the previous total or changes another month. Remove an incorrect saved summary before replacing it with an incompatible currency or cost treatment.

**Download comparison CSV** exports only the two selected months, totals, currency, basis, credit treatment, change, and whether the CSV account IDs matched or scope was declared. It omits scope labels, raw rows, account IDs, and account match markers. Confirm the amounts are appropriate to share; document scope still needs to be verified separately.

Invoice summaries and any account match markers stay in this browser on this site, separate from report downloads. Matching IDs do not verify that Google-only and all-publishers exports use the same document scope. Original CSVs and report details are not kept in history. Opening or clearing the current dashboard report does not change your saved months. The design preview keeps separate history.

## Verify a completed result before accepting a revision

The local `collectGcpQueryProjection` rehearsal expects a successful terminal BigQuery job, then pages from the same job project, ID and location. It follows the returned continuation chain exactly once and checks that the retrieved row count matches the declared total before handing any bytes to the connector. A truncated, empty, failed, oversized or inconsistent result leaves the prior accepted report unchanged. A later valid, complete result can still replace it. This validates result delivery, not financial completeness of the source: use the scoped query and reconcile to the approved invoice separately.

A real reader needs allowlisted account/table scope, authenticated job status, bounded retries and raw-response byte limits before decoding. Estimates should come from a [BigQuery dry run](https://docs.cloud.google.com/bigquery/docs/running-queries#dry-run); a live on-demand query also needs an expressly approved byte ceiling. [BigQuery result paging](https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/jobs/getQueryResults) is tied to the original job, not a fresh query per page. A job ID or a result's page count does not order billing corrections; keep accepted revision order separate. Do not treat [BigQuery time travel](https://docs.cloud.google.com/bigquery/docs/access-historical-data) as permanent invoice history or use it by default for an identity restricted by row-level policy.

### Recover a lost submission without starting another query

Before a real, separately approved submission, record one client-assigned `jobs.insert` ID, the execution project and location, and the exact approved query and byte ceiling in private pilot evidence. If the acceptance response is lost, retry only the same request with the same ID. A duplicate response calls for `jobs.get` in that project and location. Do not assume a conflict is a match: verify the original SQL, bound account and month, byte ceiling, and job identity before reading results. If the original status is unresolved or unsuccessful, keep the accepted report and stop rather than automatically issuing a new job ID. Resuming a known attempt should look up that original job. [BigQuery job-insertion recovery](https://docs.cloud.google.com/bigquery/docs/reliability-intro#retry_failed_job_insertions)

The offline `recoverGcpQueryJob` rehearsal uses injected submission and lookup callbacks: at most one replay after explicit ambiguity and one lookup. The fake transport counts one started query when the first response is lost; a pending or mismatched receipt leaves the accepted $100 report intact, and resolving the same job makes the $105 correction eligible. The rehearsal accepts the documented output-only `configuration.jobType` only as `QUERY`; the rest of the configuration must match the prepared request. The real adapter still needs authenticated status/error handling, bounded deadlines and backoff, durable attempt recording, and verification against actual receipts, including any service-added defaults. No BigQuery request was sent.

### End-to-end rehearsal through the local connector

`readGcpPilotRevision` joins job recovery, bounded streamed JSON, REST schema validation, complete pagination and the Standard CSV projection. It checks the prepared account/month before invoking transport. A final `status.errorResult` stops a `DONE` job; diagnostics alone do not override terminal status or any result checks. API-shaped fixtures with signed credits produce the same $100 report through the local connector and browser upload worker, keep the accepted report through rejected job receipts and failed pages, and publish $105 only from a complete correction. This does not authenticate tenant ownership or prove an export reconciles to an invoice. Cancelling a local read does not stop a remote job or settle its cost. [BigQuery job status](https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/Job#jobstatus) · [Cancellation](https://docs.cloud.google.com/bigquery/docs/reference/rest/v2/jobs/cancel)

## One-invoice live pilot checklist (not yet run)

1. **Confirm scope before requesting credentials or changing access.** Record a pilot alias, one existing Standard export table, its dataset location, the billing account scope, one finalized invoice month (`YYYYMM`), and the project that would pay for the query. Keep actual identifiers and invoice evidence in the approved private workspace, never in this repository or the public demo. Use a read-only identity scoped to the approved table or authorized view and grant job execution only in the approved query project, if separately authorized. A SQL account filter does not grant or enforce access control.
2. **Verify source coverage.** Check when export was enabled and last delivered, whether the location is single-region or multi-region, and whether the table or dataset was switched. Google documents that a first US/EU multi-region export can backfill to the start of the previous month and take up to five days to catch up; a regional export starts at enablement. Do not assume a re-enabled or moved export backfills a gap. If the selected invoice began before available coverage, or delivery is still catching up, mark the pilot blocked or provisional rather than reporting a reconciliation failure. [Cloud Billing export timing and limits](https://docs.cloud.google.com/billing/docs/how-to/export-data-bigquery-setup#limitations)
3. **Estimate the exact query, then get approval for live execution.** Once scoped access is approved, use a dry run for the same SQL, table, account, month, project and location intended for the real query. Record the estimated bytes and estimate uncertainty. A `LIMIT` isn't a billing cap, and a zero-byte estimate from a target protected by row-level access policies is not evidence that the scan is free. For an on-demand run get approval for a precise `maximumBytesBilled` and use that setting; stop if the estimate cannot be verified or exceeds the ceiling. No dataset creation, permanent result storage, capacity reservation, or scheduled refresh as part of this pilot. [BigQuery estimate and cost controls](https://docs.cloud.google.com/bigquery/docs/best-practices-costs#restrict_the_number_of_bytes_billed_per_query)
4. **Reconcile one completed job.** Read all result pages from the same job reference, verify the reported row count, and project the retrieved rows once. Use those exact CSV bytes in upload and connector parity and compare source SHA-256, total and allocation. Separately compare the selected invoice's finalized net amounts on the same currency, account/scope and cost treatment. Record each disposition separately: source coverage, query and pages complete, upload/connector agree, approved invoice reconciles. Neither a successful job nor matched upload bytes proves the source includes the finalized invoice.
5. **Test failures without changing accepted data.** A denied scope or incomplete read must leave the prior accepted report untouched. Replay only the already accepted immutable result for an exact retry; a refreshed query is a new observation and not a revision number by itself. Keep hosted authorization, revocation and tenant isolation as separate live release checks.

### Match the export to the actual billing documents

The query below selects the account-month, not an invoice or statement number. For the first test, choose a finalized month where the Billing Cost table shows one ordinary invoice or statement for the approved account, and confirm the document and export have the same currency and cost scope. Use the Cost table with its default filters to validate the selected document. Keep private document numbers and amounts in the approved pilot evidence only. [Google Cloud Cost table](https://docs.cloud.google.com/billing/docs/how-to/cost-table#invoice_month)

If the month has multiple documents, list which are in scope and demonstrate that they collectively cover the queried rows, or prove a narrower query slice before comparing one document. For example, $100 Google plus $25 partner can correctly total $125 for the account-month; comparing against the $100 Google invoice alone wrongly suggests a $25 discrepancy. In a split-invoice month the Standard export's publisher, seller and transaction fields can help establish the split, but are not themselves document IDs. If the mapping is not demonstrated, record **document reconciliation not verified**; the separate upload/connector same-snapshot test can still pass. [Google Cloud split invoicing](https://docs.cloud.google.com/billing/docs/how-to/split-invoice)

### Record the three independent totals

Keep the record in the approved private workspace. Confirm all amounts are from the same account, finalized invoice month, currency, and document scope. Prefer an already finalized month with verified export coverage rather than waiting for the current month.

| Evidence | What to record |
| --- | --- |
| Finalized billing document | The exact invoice's billed total or the statement's **Total new activity**. A payment transaction, previous balance, or selected project's spend is a different amount. |
| Google Cloud Cost table | The unfiltered footer for that exact document, with **No grouping**. Record whether there are split documents, later adjustments, or separately issued memos. |
| Atlas | The net total using the same complete export, or the manual Cost table CSV if no export is available. Keep the path and same-input parity result separate from the invoice outcome. |

If the document header and unfiltered footer differ, stop the invoice reconciliation and account for the gap before interpreting Atlas's difference. Multiple invoices or a credit/debit memo can explain a gap without a parser error. Do not adjust Atlas's cost rules to make the numbers match. When the header and footer agree, compare Atlas to that amount and log one outcome: reconciled, explained variance, or unresolved. An unexplained gap is not a release pass. [Google Cloud: header and footer totals](https://docs.cloud.google.com/billing/docs/how-to/cost-table#about_totals_in_the_invoice_header_and_the_cost_table_footer)

### Candidate GoogleSQL for the dry run

Use an allowlisted Standard table or an approved view that exposes these fields. Replace the illustrative table name under review, not from user-entered UI text; bind the account and month as named `STRING` parameters. Preserve original cost and individual signed credits because the Atlas projection applies credits once. No usage-month filter, cost-type filter, aggregation, or `LIMIT`. Inspect the actual partition configuration independently and dry-run the exact query. Add a partition predicate only if its coverage is independently known to include the complete approved invoice. Do not require a project label or drop account-level charges. [BigQuery partition guidance](https://docs.cloud.google.com/bigquery/docs/querying-partitioned-tables) This query has not been executed against BigQuery.

```sql
SELECT
  src.billing_account_id,
  STRUCT(src.invoice.month AS month) AS invoice,
  src.currency,
  STRUCT(src.service.description AS description) AS service,
  CAST(src.cost AS STRING) AS cost,
  ARRAY(
    SELECT AS STRUCT CAST(credit.amount AS STRING) AS amount
    FROM UNNEST(src.credits) AS credit
  ) AS credits,
  src.cost_type,
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%E6SZ', src.usage_start_time, 'UTC') AS usage_start_time,
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%E6SZ', src.usage_end_time, 'UTC') AS usage_end_time
FROM `approved-project.approved_dataset.gcp_billing_export_v1_approved` AS src
WHERE src.billing_account_id = @billing_account
  AND src.invoice.month = @invoice_month
```

The offline `makeGcpRestPageReader` rehearsal accepts the matching BigQuery result schema and decodes the API's positional, nested cells before paging and projection. A missing schema on the first page, a change to field order or type, or a null/malformed repeated-credit array stops the refresh. This runs on synthetic response pages only; an authenticated transport and raw-response limits are still required.

The injected `makeBoundedGcpJsonPageReader` rehearsal separately caps decompressed result bodies before JSON parsing, both per page and across the query (24 MiB and 48 MiB default ceilings; lower limits can be configured). The existing 20 MiB projected CSV limit still applies. A row-count page size is not a byte cap. Oversized or malformed pages abort without replacing the accepted report. These are local resource limits, not query-cost limits. A live transport still needs authentication, its own wire-byte/deadline enforcement, status handling and approved query-cost settings. [BigQuery pagination](https://docs.cloud.google.com/bigquery/docs/paging-results)

## Manual invoice check without a BigQuery export

If an approved Google Cloud invoice or statement exists but there is no existing Standard export, the [Cloud Billing Cost table](https://docs.cloud.google.com/billing/docs/how-to/cost-table) can validate the manual import only. Atlas does not need to run a BigQuery query for this check.

1. Select the exact finalized invoice or statement in **Billing → Cost table**. Reset the filters, choose **No grouping**, and confirm that the unfiltered footer matches the document header in the account's billing currency. If a month has split documents, use one explicit document; do not compare that subtotal to the whole account-month.
2. Include **Unrounded cost** and **Service description** in the download. Keep signed credit, tax, adjustment and rounding rows even when the service or project is blank. Sum the original unrounded detail amounts and round once. Do not add credits again, sum the per-row rounded `Cost` values, count summary/header metadata as charges, or add document-level taxes already in the details.
3. Inspect the downloaded layout locally. Make a separate UTF-8 CSV with one header and one row per charge. Map each signed **Unrounded cost** to `Cost`, preserve service description where present, and add the verified currency and `invoice.month` to each row. Set `AtlasGcpCostBasis` to `net_with_credits` only for a complete, verified set with the signed credits included. Do not use a guessed month from charge dates. If possible, omit billing and document IDs from the copy used by the browser.
4. Validate via [Import billing](https://emahgerefteh11.github.io/MyProduct/import.html), then compare the resulting total to the same document and footer. Keep the source file and the comparison in an approved private workspace, not in the repository or chat. If saving a monthly snapshot, label its scope so that a Google-only invoice cannot be compared to an all-publisher month as if they are the same.

Record **manual invoice reconciliation only**. This does not test the live connector, prove Standard export coverage, or measure owner/tag coverage. The base BigQuery pilot query selects service, not ownership. Report any unresolved document or rounding difference without changing Atlas's cost rules.

## Next

An owner must identify the existing export and approve scoped read access before attempting the dry run. Keep finance reconciliation and live authorization separate from the local parity checks. Browser-local history does not sync between devices or accept connector revisions automatically. Live BigQuery execution, cloud spend, and hosted deployment require approval.
