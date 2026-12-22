/* Current report and opt-in invoice summaries, stored only in this browser. */
(function (root) {
    'use strict';
    const DATABASE = 'cloud-cost-atlas-design-preview', STORE = 'reports', HISTORY = 'gcp-invoice-history';
    const ACCOUNT_KEY = 'gcp-invoice-account-key';
    const MAX_MONTHS = 120;
    const treatments = Object.freeze({
        net_with_credits: 'After credits',
        before_credits: 'Before credits',
        unknown: 'Unknown credit treatment',
    });
    // SIX ISO 4217 List One (2026-09-17) and List Three (2026-01-01), deduplicated.
    // Exclude XTS (testing) and XXX (no currency). Historical codes retain their own denomination.
    // Update from the maintenance agency's linked XML lists, not from browser locale data:
    // https://www.six-group.com/en/products-services/financial-information/market-reference-data/data-standards.html
    const invoiceCurrencies = new Set((
        'ADP AED AFA AFN ALK ALL AMD ANG AOA AOK AON AOR ARA ARP ARS ARY ATS AUD AWG AYM AZM ' +
        'AZN BAD BAM BBD BDT BEC BEF BEL BGJ BGK BGL BGN BHD BIF BMD BND BOB BOP BOV BRB BRC ' +
        'BRE BRL BRN BRR BSD BTN BUK BWP BYB BYN BYR BZD CAD CDF CHC CHE CHF CHW CLF CLP CNY ' +
        'COP COU CRC CSD CSJ CSK CUC CUP CVE CYP CZK DDM DEM DJF DKK DOP DZD ECS ECV EEK EGP ' +
        'ERN ESA ESB ESP ETB EUR FIM FJD FKP FRF GBP GEK GEL GHC GHP GHS GIP GMD GNE GNF GNS ' +
        'GQE GRD GTQ GWE GWP GYD HKD HNL HRD HRK HTG HUF IDR IEP ILP ILR ILS INR IQD IRR ISJ ' +
        'ISK ITL JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAJ LAK LBP LKR LRD LSL LSM ' +
        'LTL LTT LUC LUF LUL LVL LVR LYD MAD MDL MGA MGF MKD MLF MMK MNT MOP MRO MRU MTL MTP ' +
        'MUR MVQ MVR MWK MXN MXP MXV MYR MZE MZM MZN NAD NGN NIC NIO NLG NOK NPR NZD OMR PAB ' +
        'PEH PEI PEN PES PGK PHP PKR PLN PLZ PTE PYG QAR RHD ROK ROL RON RSD RUB RUR RWF SAR ' +
        'SBD SCR SDD SDG SDP SEK SGD SHP SIT SKK SLE SLL SOS SRD SRG SSP STD STN SUR SVC SYP ' +
        'SZL THB TJR TJS TMM TMT TND TOP TPE TRL TRY TTD TWD TZS UAH UAK UGS UGW UGX USD USN ' +
        'USS UYI UYN UYP UYU UYW UZS VEB VED VEF VES VNC VND VUV WST XAD XAF XAG XAU XBA XBB ' +
        'XBC XBD XCD XCG XDR XEU XFO XFU XOF XPD XPF XPT XRE XSU XUA YDD YER YUD YUM YUN ZAL ' +
        'ZAR ZMK ZMW ZRN ZRZ ZWC ZWD ZWG ZWL ZWN ZWR'
    ).split(' '));
    const supportedInvoiceCurrency = code => invoiceCurrencies.has(code);
    function invoiceCurrencyBlock(analysis) {
        if (typeof analysis?.currency !== 'string' || !/^[A-Z]{3}$/.test(analysis.currency)
            || analysis.sources?.some(source => source.assumedCurrencyRows)) return 'missing';
        return supportedInvoiceCurrency(analysis.currency) ? null : 'unsupported';
    }
    const hasTreatment = value => value === 'net_with_credits' || value === 'before_credits';
    const declaredScope = value => typeof value === 'string' && value.trim().length > 0 && value.trim().length <= 80;
    const slot = snapshot => JSON.stringify([snapshot.series, snapshot.month]);
    const context = snapshot => JSON.stringify([snapshot.series, snapshot.currency, snapshot.basis, snapshot.credits]);
    const knownAccount = snapshot => typeof snapshot?.accountMarker === 'string' && /^[0-9a-f]{64}$/.test(snapshot.accountMarker);
    const differentAccounts = (a, b) => knownAccount(a) && knownAccount(b) && a.accountMarker !== b.accountMarker;
    const requiresPartsConfirmation = report => report?.analysis?.sources?.length > 1 || report?.analysis?.sourceCount > 1;
    function snapshotFor(report, series, declaration, partsRelationship) {
        const a = report?.analysis;
        if (report?.sampleData !== false || !/^[1-9]\d{3}(?:0[1-9]|1[0-2])$/.test(a?.invoiceMonth)) {
            throw new Error('Save history from one explicit Google Cloud invoice month at a time.');
        }
        if (a.gcpMixedBillingAccounts === true) {
            throw new Error('Separate Google Cloud billing accounts before saving an invoice month.');
        }
        const currencyBlock = invoiceCurrencyBlock(a);
        if (currencyBlock === 'missing') {
            throw new Error('The billing currency must be present on every row to save a month.');
        }
        if (currencyBlock === 'unsupported') {
            throw new Error(`History cannot save ${a.currency}. Check the currency in the source CSV; Atlas does not convert it.`);
        }
        if (requiresPartsConfirmation(report)) {
            if (partsRelationship === 'overlapping_views') {
                throw new Error('Import just one complete invoice view before saving this month. These files may count the same costs twice.');
            }
            if (partsRelationship !== 'disjoint_parts') {
                throw new Error('Confirm the files are non-overlapping parts of the same invoice delivery.');
            }
        }
        if (!declaredScope(series)) throw new Error('Name the billing account or export scope using 1 to 80 characters.');
        if (!['billed', 'effective'].includes(a.costBasis) || !/^-?\d{1,16}(?:\.\d{1,4})?$/.test(a.invoiceTotal)) {
            throw new Error('This report does not contain a supported invoice total.');
        }
        const credits = hasTreatment(a.gcpCreditTreatment) ? a.gcpCreditTreatment
            : a.gcpCreditTreatment === 'not_declared' && hasTreatment(declaration) ? declaration : 'unknown';
        return {series: series.trim(), month: a.invoiceMonth, currency: a.currency, basis: a.costBasis,
            credits, total: a.invoiceTotal};
    }
    function comparisonBlock(earlier, later) {
        if (!earlier || !later) return 'missing';
        if (earlier.month === later.month) return 'same-month';
        if (earlier.month > later.month) return 'order';
        if (earlier.series !== later.series) return 'scope';
        if (differentAccounts(earlier, later)) return 'account';
        if (!supportedInvoiceCurrency(earlier.currency) || !supportedInvoiceCurrency(later.currency)) return 'unsupported-currency';
        if (earlier.currency !== later.currency) return 'currency';
        if (earlier.basis !== later.basis) return 'basis';
        if (!hasTreatment(earlier.credits) || !hasTreatment(later.credits)) return 'unknown-credits';
        if (earlier.credits !== later.credits) return 'credits';
        return null;
    }
    function compare(earlier, later) {
        if (comparisonBlock(earlier, later) !== null) return null;
        const places = Math.max(...[earlier, later].map(r => r.total.split('.')[1]?.length || 0));
        const scale = raw => {
            const [whole, fraction = ''] = raw.replace(/^-/, '').split('.');
            return (raw.startsWith('-') ? -1n : 1n) * BigInt(whole + fraction.padEnd(places, '0'));
        };
        const delta = scale(later.total) - scale(earlier.total);
        const abs = (delta < 0n ? -delta : delta).toString().padStart(places + 1, '0');
        return (delta < 0n ? '-' : '') + (places ? abs.slice(0, -places) + '.' + abs.slice(-places) : abs);
    }
    function comparisonCSV(earlier, later) {
        const valid = snapshot => snapshot && /^[1-9]\d{3}(?:0[1-9]|1[0-2])$/.test(snapshot.month)
            && supportedInvoiceCurrency(snapshot.currency) && ['billed', 'effective'].includes(snapshot.basis)
            && hasTreatment(snapshot.credits) && typeof snapshot.total === 'string' && /^-?\d{1,16}(?:\.\d{1,4})?$/.test(snapshot.total);
        if (!valid(earlier) || !valid(later)) return null;
        const delta = compare(earlier, later);
        if (delta === null) return null;
        const scopeEvidence = knownAccount(earlier) && knownAccount(later) ? 'account_ids_match' : 'declared_scope';
        // Only validated, fixed-format values leave the browser; never export the scope label, record IDs or match markers.
        const header = 'earlier_invoice_month,later_invoice_month,currency,cost_basis,credit_treatment,earlier_total,later_total,change,account_scope_evidence';
        const row = [earlier.month, later.month, earlier.currency, earlier.basis, earlier.credits,
            earlier.total, later.total, delta, scopeEvidence];
        return header + '\r\n' + row.join(',') + '\r\n';
    }
    async function access(mode, operation) {
        if (!root.indexedDB) throw new Error('Browser storage is unavailable. Download the report or enable site storage to open it here.');
        const db = await new Promise((resolve, reject) => {
            const request = root.indexedDB.open(DATABASE, 1);
            request.onupgradeneeded = () => request.result.createObjectStore(STORE);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(new Error('Could not open browser report storage. Download the report or enable site storage.'));
            request.onblocked = () => reject(new Error('Close other Cloud Cost Atlas tabs, then try again.'));
        });
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(STORE, mode);
            let result = () => null;
            transaction.oncomplete = () => { db.close(); resolve(result()); };
            transaction.onabort = transaction.onerror = () => { db.close(); reject(new Error('Could not save or read this report. Browser storage may be full or disabled. Download the report to keep a copy.')); };
            const request = operation(transaction.objectStore(STORE));
            result = typeof request === 'function' ? request : () => request.result ?? null;
        });
    }
    function updateHistory(action) {
        return access('readwrite', store => {
            const request = store.get(HISTORY);
            let result;
            request.onsuccess = () => {
                const current = request.result || [];
                const {next, outcome} = action(current);
                if (next) store.put(next, HISTORY);
                result = {outcome, summaries: next || current};
            };
            return () => result;
        });
    }
    async function invoiceAccountKey() {
        const stored = await access('readonly', store => store.get(ACCOUNT_KEY));
        if (stored) return stored;
        const candidate = await root.crypto.subtle.generateKey({name: 'HMAC', hash: 'SHA-256'}, false, ['sign']);
        // A serialized read/write transaction keeps concurrent tabs on the same key.
        return access('readwrite', store => {
            const request = store.get(ACCOUNT_KEY);
            let key;
            request.onsuccess = () => {
                key = request.result || candidate;
                if (!request.result) store.put(key, ACCOUNT_KEY);
            };
            return () => key;
        });
    }
    root.ReportStore = {
        get: () => access('readonly', store => store.get('current')),
        getAccepted: () => access('readwrite', store => {
            const current = store.get('current');
            const token = store.get('current-acceptance');
            let accepted = null;
            token.onsuccess = () => {
                if (!current.result) return;
                const id = token.result ?? root.crypto.randomUUID();
                if (token.result == null) store.put(id, 'current-acceptance');
                accepted = {report: current.result, id};
            };
            return () => accepted;
        }),
        save: report => {
            const id = root.crypto.randomUUID();
            return access('readwrite', store => {
                store.put(id, 'current-acceptance');
                return store.put(report, 'current');
            });
        },
        clear: id => access('readwrite', store => {
            const current = store.get('current');
            const token = store.get('current-acceptance');
            let cleared = false;
            token.onsuccess = () => {
                if (!current.result || !id || token.result !== id) return;
                store.delete('current');
                store.delete('current-acceptance');
                cleared = true;
            };
            return () => cleared;
        }),
        getHistory: async () => await access('readonly', store => store.get(HISTORY)) || [],
        invoiceAccountKey,
        saveMonth: (report, series, declaration, confirmedId, partsRelationship, accountMarker) => {
            const snapshot = snapshotFor(report, series, declaration, partsRelationship);
            if (accountMarker !== undefined) {
                snapshot.accountMarker = accountMarker;
                if (!knownAccount(snapshot)) throw new Error('The browser-local account check failed. Validate your files again.');
            }
            const id = root.crypto.randomUUID();
            return updateHistory(summaries => {
                const existing = summaries.find(s => slot(s) === slot(snapshot));
                if (existing && context(existing) !== context(snapshot)) return {outcome: 'incompatible'};
                if (summaries.some(s => s.series === snapshot.series && differentAccounts(s, snapshot))) return {outcome: 'account-mismatch'};
                if (knownAccount(existing) && !knownAccount(snapshot) && existing.total !== snapshot.total) return {outcome: 'account-required'};
                if (existing?.total === snapshot.total && (!knownAccount(snapshot) || knownAccount(existing))) return {outcome: 'unchanged'};
                if (existing && existing.id !== confirmedId) return {outcome: 'confirm'};
                if (!existing && confirmedId) return {outcome: 'changed'};
                if (!existing && summaries.length >= MAX_MONTHS) return {outcome: 'full'};
                return {outcome: existing ? 'replaced' : 'saved', next: [...summaries.filter(s => s !== existing), {...snapshot, id}]};
            });
        },
        deleteMonth: id => updateHistory(summaries => {
            const next = summaries.filter(s => s.id !== id);
            return next.length === summaries.length ? {outcome: 'changed'} : {outcome: 'removed', next};
        }),
    };
    const history = Object.freeze({snapshotFor, invoiceCurrencyBlock, compare, comparisonBlock, comparisonCSV, treatments, slot, declaredScope, requiresPartsConfirmation, knownAccount, differentAccounts});
    root.InvoiceHistory = history;
    if (typeof module !== 'undefined' && module.exports) module.exports = history;
})(globalThis);
