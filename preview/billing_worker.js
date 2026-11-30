'use strict';
importScripts('../billing_import.js');
let prepared = [];
// Count only unquoted separators in the first logical CSV record.
function detectDelimiter(text) {
    const counts = {',': 0, ';': 0, '\t': 0};
    let quoted = false;
    for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (ch === '"') {
            if (quoted && text[i + 1] === '"') i++;
            else quoted = !quoted;
        } else if (!quoted) {
            if (ch === '\n' || ch === '\r') break;
            if (ch in counts) counts[ch]++;
        }
    }
    return Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0];
}
let invoiceAccount = null;
function gcpInvoiceAccount(files, configs) {
    let account;
    for (let i = 0; i < files.length; i++) {
        if (configs[i]?.format !== 'gcp') return null;
        const file = files[i], index = file.headers.findIndex(header => header.toLowerCase() === 'billing_account_id');
        if (index < 0) return null;
        for (const record of file.records) {
            const value = record.cells[index]?.trim().toUpperCase();
            if (!/^[0-9A-Z]{6}(?:-[0-9A-Z]{6}){2}$/.test(value || '') || (account && account !== value)) return null;
            account = value;
        }
    }
    return account || null;
}
self.onmessage = async ({data}) => {
    const {id, type} = data;
    try {
        if (type === 'prepare') {
            prepared = []; invoiceAccount = null;
            const {files} = data, {LIMITS} = BillingImport;
            if (!files.length || files.length > LIMITS.files) throw new Error(`Choose 1–${LIMITS.files} CSV files.`);
            if (files.reduce((n, f) => n + f.size, 0) > LIMITS.bytes) throw new Error('The selected files exceed 20 MiB combined. Use smaller exports or the command-line analyzer.');
            const next = [];
            for (const file of files) {
                try {
                    if (!/\.csv$/i.test(file.name)) throw new Error('Choose an uncompressed .csv file encoded as UTF-8.');
                    const bytes = await file.arrayBuffer();
                    const text = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
                    const delimiter = data.delimiter === 'auto' ? detectDelimiter(text) : data.delimiter;
                    const parsed = BillingImport.parseCSV(text, delimiter);
                    const digest = await crypto.subtle.digest('SHA-256', bytes);
                    next.push({name: file.name, size: file.size, delimiter, ...parsed, sha256: Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('')});
                } catch (e) { throw new Error(`${file.name}: ${e.message}`); }
            }
            if (next.reduce((n, f) => n + f.records.length, 0) > LIMITS.rows) throw new Error(`Choose at most ${LIMITS.rows.toLocaleString()} rows across all files.`);
            prepared = next;
            self.postMessage({id, result: next.map(f => ({name: f.name, size: f.size, headers: f.headers, rows: f.records.length, sample: f.records.slice(0, 5), detected: BillingImport.detect(f.headers)}))});
        } else if (type === 'validate') {
            if (!prepared.length) throw new Error('Choose and read your billing files first.');
            invoiceAccount = null;
            const result = BillingImport.validate(prepared, data.configs, data.currency);
            if (result.ok && result.report.analysis.invoiceMonth) invoiceAccount = gcpInvoiceAccount(prepared, data.configs);
            self.postMessage({id, result: {...result, hasInvoiceAccount: !!invoiceAccount}});
        } else if (type === 'invoice-account-marker') {
            if (!invoiceAccount || !data.key) throw new Error('This CSV account could not be checked locally. Validate your files again.');
            const bytes = new TextEncoder().encode(JSON.stringify(['atlas-gcp-invoice-account', data.series, invoiceAccount]));
            const mac = await crypto.subtle.sign('HMAC', data.key, bytes);
            self.postMessage({id, result: Array.from(new Uint8Array(mac), b => b.toString(16).padStart(2, '0')).join('')});
        } else throw new Error('Unknown import action.');
    } catch (e) { self.postMessage({id, error: e.message}); }
};
