# Cloud Cost Atlas release status

Checkpoint: 2026-11-30. The public demo is available; the live AWS MVP release gate is open.

| Step | Status | Evidence or next action |
| --- | --- | --- |
| Show the app without installing anything | Public demo | Open the [Vercel homepage](https://cloud-cost-atlas-demo.vercel.app/) and use the [walkthrough](demo.md). Supported billing CSVs are processed in the browser. The Google Cloud example shows $100 in October and $130 in November; an October correction changes October to $105, not $205. The public site has no live cloud connection. |
| Compare and download saved Google Cloud months | Newer browser build | The [browser tests](https://github.com/emahgerefteh11/MyProduct/actions/runs/46400199784/job/141784378815) cover known-account mismatches, compatible pairs, confirmed replacement, and downloads without account identifiers or scope labels. These changes are on main, not the pinned Vercel demo. Saved months do not transfer between sites or browsers. |
| Match upload and connector results | Tested offline | Synthetic AWS and Google Cloud fixtures both check $100 initial, $100 exact retry, and $105 corrected. A failed refresh preserves the last accepted result. This establishes fixture parity, not a reconciliation with a real cloud bill. |
| Reconcile a real Google Cloud billing document | Waiting on approved input | Identify one existing Standard usage-cost export and the matching finalized billing document. Confirm the month, currency, and document scope. Then approve scoped read access; use a dry run before separately approving a bounded query. See the [Google Cloud preflight](gcp-pilot.md). |
| Prove the live AWS release flow | Waiting on approved account and export | Verify an eligible existing Legacy CUR delivery, then test authenticated reads, same-report parity, retries, failure and revocation, tenant isolation, and the approved deployed customer flow. See the [AWS release checks](aws-pilot.md). Mark MVP complete only after these live checks pass. |

## Pilot decision points

1. Use an existing export before considering a new one. Do not provision resources, grant new access, authorize cost, or deploy live services during preflight.
2. If a Google Cloud document exists without a matching export, the Cost table CSV fallback can validate manual upload. It cannot establish live connector parity.
3. Keep source files, account identifiers, credentials, and document details in the approved private environment. Record only sanitized evidence outside it.
