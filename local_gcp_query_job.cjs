'use strict';

const {isDeepStrictEqual} = require('node:util');

const refKeys = ['projectId', 'jobId', 'location'];
const expectedParams = ['billing_account', 'invoice_month'];

// Offline transport contract. The caller supplies a previously prepared
// attempt. The transport classifies insertion outcomes; job receipts can
// include the documented output-only QUERY job type.
async function recoverGcpQueryJob({attempt, submit, lookup, resume = false} = {}) {
    const request = structuredClone(attempt);
    const ref = request?.jobReference;
    const config = request?.configuration;
    const query = config?.query;
    if (!refKeys.every(key => typeof ref?.[key] === 'string' && /^[\w-]+$/.test(ref[key]))
        || Object.keys(ref).length !== refKeys.length
        || Object.keys(request).length !== 2
        || !query || Object.keys(config).length !== 1
        || Object.keys(query).length !== 5
        || typeof query.query !== 'string' || !query.query.trim() || query.useLegacySql !== false
        || query.parameterMode !== 'NAMED' || typeof query.maximumBytesBilled !== 'string'
        || !/^[1-9]\d{0,18}$/.test(query.maximumBytesBilled)
        || BigInt(query.maximumBytesBilled) > 9223372036854775807n
        || !validScopeParams(query.queryParameters)
        || typeof lookup !== 'function' || (!resume && typeof submit !== 'function')) {
        throw new Error('Expected one prepared GCP job, approved query scope and byte ceiling.');
    }

    let receipt;
    if (!resume) {
        let insert;
        for (let n = 0; n < 2; n++) {
            insert = await submit(structuredClone(request));
            if (insert?.outcome !== 'ambiguous') break;
        }
        if (insert?.outcome === 'accepted') {
            verifyIdentity(insert.job, request);
            receipt = insert.job;
        } else if (!['duplicate', 'ambiguous'].includes(insert?.outcome)) {
            throw new Error('GCP query submission was rejected or not recognized.');
        }
    }
    // Polling, HTTP status classification, transport exceptions and deadlines
    // are owned by the caller. Resume never submits a replacement job.
    if (!receipt || ['PENDING', 'RUNNING'].includes(receipt.status?.state)) {
        receipt = await lookup({...ref});
    }
    if (!receipt) throw new Error('GCP query status is unresolved.');
    verifyIdentity(receipt, request);
    if (receipt.status?.state !== 'DONE' || receipt.status.errorResult != null) {
        throw new Error('GCP query has not completed successfully.');
    }
    return {jobReference: {...ref}, status: {state: 'DONE'}};
}

function verifyIdentity(job, request) {
    let config = job?.configuration;
    if (config && Object.hasOwn(config, 'jobType')) {
        const {jobType, ...rest} = config;
        if (jobType !== 'QUERY') throw new Error('GCP query receipt has an unexpected job type.');
        config = rest;
    }
    if (!refKeys.every(key => job?.jobReference?.[key] === request.jobReference[key])
        || !isDeepStrictEqual(config, request.configuration)) {
        throw new Error('GCP query receipt does not match the prepared job scope and request.');
    }
}

function validScopeParams(params) {
    if (!Array.isArray(params) || params.length !== expectedParams.length) return false;
    return expectedParams.every((name, i) => {
        const p = params[i];
        const value = p?.parameterValue?.value;
        return p?.name === name && typeof value === 'string'
            && (i === 0 ? value.trim() !== '' : /^\d{4}(?:0[1-9]|1[0-2])$/.test(value))
            && isDeepStrictEqual(p, {name, parameterType: {type: 'STRING'}, parameterValue: {value}});
    });
}

module.exports = {recoverGcpQueryJob};
