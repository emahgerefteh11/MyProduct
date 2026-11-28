'use strict';

const {recoverGcpQueryJob} = require('./local_gcp_query_job.cjs');
const {makeBoundedGcpJsonPageReader} = require('./local_gcp_json_body.cjs');
const {makeGcpRestPageReader} = require('./local_gcp_rest_rows.cjs');
const {collectGcpQueryProjection} = require('./local_gcp_query_results.cjs');

// Offline composition only: source ownership, prepared attempt and revision
// order come from the caller. No live transport or persistence is provided.
async function readGcpPilotRevision({
    billingAccount, invoiceMonth, attempt, revision, submit, lookup, resume = false, readPageBody,
    pageLimits, signal,
} = {}) {
    signal?.throwIfAborted();
    const prepared = structuredClone(attempt);
    const params = prepared?.configuration?.query?.queryParameters;
    if (!Number.isSafeInteger(revision) || revision < 1 || typeof billingAccount !== 'string' || !billingAccount.trim()
        || typeof invoiceMonth !== 'string' || !/^[1-9]\d{3}(?:0[1-9]|1[0-2])$/.test(invoiceMonth)
        || !Array.isArray(params) || params[0]?.parameterValue?.value !== billingAccount
        || params[1]?.parameterValue?.value !== invoiceMonth) {
        throw new Error('GCP prepared query does not match the selected account, month or revision.');
    }

    // Create independent page budgets and schema state for every read. Fail
    // invalid transport/limits before any callback can start a query.
    const readRawPage = makeBoundedGcpJsonPageReader(readPageBody, {...pageLimits, signal});
    const readPage = makeGcpRestPageReader(readRawPage);
    const guard = callback => typeof callback === 'function' ? async input => {
        signal?.throwIfAborted();
        const result = await callback(input, {signal});
        signal?.throwIfAborted();
        return result;
    } : callback;

    const job = await recoverGcpQueryJob({attempt: prepared, submit: guard(submit), lookup: guard(lookup), resume});
    const bytes = await collectGcpQueryProjection({job, billingAccount, invoiceMonth, readPage});
    signal?.throwIfAborted();
    return {revision, bytes};
}

module.exports = {readGcpPilotRevision};
