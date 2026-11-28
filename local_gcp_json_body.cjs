'use strict';

const {addAbortSignal} = require('node:stream');

const MIB = 1024 * 1024;
const DEFAULTS = Object.freeze({maxPageBytes: 24 * MIB, maxJobBytes: 48 * MIB});
const bounded = (n, cap) => Number.isSafeInteger(n) && n >= 1 && n <= cap;

// Bound the decompressed HTTP body before text decoding and JSON parsing.
// The separately injected transport owns authentication, status, the deadline,
// compressed-wire limits, and the conversion to a Node byte stream.
function makeBoundedGcpJsonPageReader(readPageBody, {
    maxPageBytes = DEFAULTS.maxPageBytes, maxJobBytes = DEFAULTS.maxJobBytes, signal,
} = {}) {
    if (typeof readPageBody !== 'function' || !bounded(maxPageBytes, DEFAULTS.maxPageBytes) ||
        !bounded(maxJobBytes, DEFAULTS.maxJobBytes) || maxPageBytes > maxJobBytes) {
        throw new TypeError('A GCP response reader and valid byte limits are required.');
    }
    let used = 0, failed = false, pending = false;
    return async request => {
        if (failed || pending) throw new Error('Use one sequential reader per GCP query result.');
        pending = true;
        let body;
        try {
            signal?.throwIfAborted();
            body = await readPageBody({...request, signal});
            signal?.throwIfAborted();
            if (typeof body?.[Symbol.asyncIterator] !== 'function' || typeof body?.destroy !== 'function') {
                throw new Error('Expected a GCP response byte stream.');
            }
            if (signal) addAbortSignal(signal, body);
            const chunks = [];
            let seen = 0;
            for await (const chunk of body) {
                if (!(chunk instanceof Uint8Array)) throw new Error('Expected bytes in GCP response.');
                seen += chunk.byteLength;
                if (seen > maxPageBytes) throw new Error('GCP result page exceeds its response byte limit.');
                if (seen > maxJobBytes - used) throw new Error('GCP query result exceeds its cumulative response byte limit.');
                if (chunk.byteLength) {
                    if (chunks.length >= 65536) throw new Error('GCP result page is too fragmented.');
                    chunks.push(Buffer.from(chunk));
                }
            }
            signal?.throwIfAborted();
            let page;
            try {
                page = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(Buffer.concat(chunks, seen)));
            } catch {
                throw new Error('GCP result page is not valid UTF-8 JSON.');
            }
            if (!page || typeof page !== 'object' || Array.isArray(page)) throw new Error('Expected a GCP JSON result object.');
            used += seen;
            return page;
        } catch (error) {
            failed = true;
            throw error;
        } finally {
            pending = false;
            if (typeof body?.destroy === 'function' && !body.destroyed) body.destroy();
        }
    };
}
module.exports = {makeBoundedGcpJsonPageReader};
