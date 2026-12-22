'use strict';
(() => {
    const $ = id => document.getElementById(id);
    let selected = [], prepared = [], configs = [], validation = null, worker = null, sequence = 0, busy = false;
    const pending = new Map();
    let history = [];
    const chosenInvoiceSlots = new Map();
    const invoiceMonthLabel = month => month.slice(0, 4) + '-' + month.slice(4);
    const formatInvoice = (total, currency, signDisplay = 'auto') =>
        new Intl.NumberFormat(undefined, {style: 'currency', currency, signDisplay}).format(total);
    function invoiceEligible(report) {
        const a = report?.analysis;
        return Boolean(a?.invoiceMonth && a.gcpMixedBillingAccounts !== true && InvoiceHistory.invoiceCurrencyBlock(a) === null);
    }
    function node(tag, text, className) { const el = document.createElement(tag); if (text != null) el.textContent = text; if (className) el.className = className; return el; }
    function showError(message) { $('error').textContent = message; $('error').hidden = false; $('error').focus(); }
    function resetError() { $('error').hidden = true; $('error').textContent = ''; }
    function canAccept() { return validation?.ok && (!validation.warnings.length || $('acknowledge').checked); }
    const hasPartsConfirmation = report => !InvoiceHistory.requiresPartsConfirmation(report) || $('invoice-parts').value === 'disjoint_parts';
    function updatePartsHelp() {
        $('invoice-parts-help').textContent = $('invoice-parts').value === 'overlapping_views'
            ? 'History cannot be saved from overlapping views. Import just one complete view. For a correction, use only the corrected file or its non-overlapping parts.'
            : 'For a correction, upload only the corrected file or its non-overlapping parts.';
    }
    function buttons() {
        document.querySelectorAll('button, select, input').forEach(el => { el.disabled = busy || el.hasAttribute('data-fixed-basis'); });
        $('read-files').disabled = busy || !selected.length;
        $('download-report').disabled = busy || !canAccept();
        refreshComparisonDownload();
        $('open-report').disabled = busy || !canAccept();
        $('save-invoice-button').disabled = busy || !canAccept() || !invoiceEligible(validation.report)
            || !InvoiceHistory.declaredScope($('invoice-series').value) || !hasPartsConfirmation(validation?.report);
    }
    function showStep(step) {
        for (let n = 1; n <= 3; n++) {
            $('step-' + n).hidden = n !== step;
            if (n === step) $('step-label-' + n).setAttribute('aria-current', 'step');
            else $('step-label-' + n).removeAttribute('aria-current');
        }
        $({1: 'choose-title', 2: 'mapping-title', 3: 'preview-title'}[step]).focus();
    }
    function ask(type, payload) {
        if (!worker) {
            worker = new Worker('billing_worker.js');
            worker.onmessage = ({data}) => {
                const promise = pending.get(data.id); if (!promise) return;
                pending.delete(data.id); data.error ? promise.reject(new Error(data.error)) : promise.resolve(data.result);
            };
            worker.onerror = () => {
                for (const promise of pending.values()) promise.reject(new Error('The import worker could not run. Reload this page and try smaller files.'));
                pending.clear(); worker.terminate(); worker = null;
            };
        }
        return new Promise((resolve, reject) => { const id = ++sequence; pending.set(id, {resolve, reject}); worker.postMessage({id, type, ...payload}); });
    }
    async function action(message, task) {
        if (busy) return;
        busy = true; resetError(); $('status').textContent = message; $('status').hidden = false; buttons();
        try { await task(); } catch (e) { showError(e.message); }
        finally { busy = false; $('status').hidden = true; buttons(); }
    }
    function choose(files) {
        if (busy) return;
        resetError();
        const next = [...selected, ...Array.from(files)];
        if (next.length > BillingImport.LIMITS.files) { showError('Choose at most 10 CSV files. Remove a file before adding more.'); return; }
        if (next.reduce((n, f) => n + f.size, 0) > BillingImport.LIMITS.bytes) { showError('Choose at most 20 MiB of files combined. Use smaller exports or the command-line analyzer.'); return; }
        if (next.some(f => !/\.csv$/i.test(f.name))) { showError('Choose uncompressed .csv files. Unzip compressed exports first.'); return; }
        selected = next; validation = null; renderFiles();
    }
    function renderFiles() {
        $('selected-files').replaceChildren();
        selected.forEach((file, index) => {
            const li = node('li'); li.append(node('span', `${file.name} · ${(file.size / 1024).toFixed(1)} KiB`));
            const remove = node('button', 'Remove', 'secondary'); remove.type = 'button'; remove.setAttribute('aria-label', `Remove ${file.name}`);
            remove.onclick = () => { selected.splice(index, 1); validation = null; renderFiles(); };
            li.append(remove); $('selected-files').append(li);
        }); buttons();
    }
    function selectField(parent, label, id, choices, value, onChange, required = false) {
        const wrapper = node('label', label, 'field' + (required ? ' required' : '')); wrapper.htmlFor = id;
        const select = node('select'); select.id = id;
        for (const [val, title] of choices) { const option = node('option', title); option.value = val; select.append(option); }
        select.value = value; select.onchange = () => { validation = null; onChange(select.value); buttons(); };
        wrapper.append(select); parent.append(wrapper); return select;
    }
    function renderMappings() {
        $('mappings').replaceChildren();
        prepared.forEach((file, i) => {
            const config = configs[i], section = node('section', null, 'mapping-file');
            section.append(node('h3', file.name), node('p', `${file.rows.toLocaleString()} rows · ${file.headers.length} columns · Detected: ${BillingImport.FORMATS[file.detected.format]}`, 'muted small'));
            const basic = node('div', null, 'mapping-grid');
            selectField(basic, 'Export format', `format-${i}`, Object.entries(BillingImport.FORMATS), config.format, value => { configs[i] = BillingImport.detect(file.headers, value); renderMappings(); });
            selectField(basic, 'Provider when no provider value is present', `provider-${i}`, [['unknown', 'Unknown / not specified'], ['aws', 'AWS'], ['azure', 'Azure'], ['gcp', 'Google Cloud']], config.provider, value => { config.provider = value; });
            const basis = selectField(basic, 'Cost basis', `basis-${i}`, [['billed', 'Billed cost'], ['effective', 'Effective cost']], config.costBasis, value => { config.costBasis = value; });
            function syncBasis() {
                const canonical = BillingImport.mappedCostBasis(config.mapping.cost);
                basis.toggleAttribute('data-fixed-basis', config.format === 'focus' && Boolean(canonical));
                if (canonical) { config.costBasis = canonical; basis.value = canonical; }
            }
            syncBasis();
            section.append(basic);
            const grid = node('div', null, 'mapping-grid');
            const advanced = node('details', null, 'optional-mappings'); advanced.append(node('summary', 'Resource IDs, dates, and tags (optional)'));
            const optional = node('div', null, 'mapping-grid');
            for (const [key, label] of Object.entries(BillingImport.FIELDS)) {
                selectField(['cost', 'currency', 'service', 'product', 'platform', 'environment'].includes(key) ? grid : optional, label, `map-${i}-${key}`, [['', key === 'cost' ? 'Choose a cost column…' : 'Not mapped'], ...file.headers.map(h => [h, h])], config.mapping[key], value => {
                    config.mapping[key] = value;
                    if (key === 'cost') syncBasis();
                }, key === 'cost');
            }
            advanced.append(optional); section.append(grid, advanced);
            const details = node('details'); details.append(node('summary', 'Preview the first 5 rows'));
            const scroll = node('div', null, 'table-scroll'), table = node('table', null, 'sample'), head = node('thead'), header = node('tr'), body = node('tbody');
            file.headers.forEach(h => header.append(node('th', h))); head.append(header);
            file.sample.forEach(row => { const tr = node('tr'); row.cells.forEach(c => { const td = node('td', c.length > 180 ? c.slice(0, 180) + '…' : c); tr.append(td); }); body.append(tr); });
            table.append(head, body); scroll.append(table); details.append(scroll); section.append(details); $('mappings').append(section);
        });
    }
    function tableRows(id, rows) { $(id).replaceChildren(); rows.forEach(values => { const tr = node('tr'); values.forEach(value => tr.append(node('td', String(value)))); $(id).append(tr); }); }
    function renderInvoiceSave(report) {
        const a = report?.analysis;
        $('save-invoice').hidden = !a?.sources.some(s => s.schema === 'gcp');
        $('invoice-save-fields').hidden = !invoiceEligible(report);
        $('invoice-credit-field').hidden = a?.gcpCreditTreatment !== 'not_declared';
        $('invoice-credits').value = '';
        $('invoice-parts-field').hidden = !InvoiceHistory.requiresPartsConfirmation(report);
        $('invoice-parts').value = '';
        updatePartsHelp();
        $('invoice-save-status').hidden = true;
        const month = a?.invoiceMonth;
        const treatment = InvoiceHistory.treatments[a?.gcpCreditTreatment];
        $('invoice-save-help').textContent = !month ? 'This upload is not one verified invoice month. Separate exports by the invoice.month field before saving.'
            : a.gcpMixedBillingAccounts === true ? 'Separate Google Cloud billing accounts before saving an invoice month.'
            : InvoiceHistory.invoiceCurrencyBlock(a) === 'missing' ? 'History needs an explicit billing currency on every row.'
            : InvoiceHistory.invoiceCurrencyBlock(a) === 'unsupported' ? `History cannot save ${a.currency}. Check the currency in the source CSV. You can still open or download this report; Atlas does not convert the currency.`
            : `Invoice ${invoiceMonthLabel(month)}${treatment ? ' · ' + treatment : ''}. Use a unique label per account and document scope, not the account ID.`
                + (validation?.hasInvoiceAccount ? ' Atlas can check the account ID against other saved months in this browser.' : ' No complete account ID is available. History relies on the scope you declare.')
                + (a.gcpCreditTreatment === 'unverified' ? ' Credit treatment is unverified, so no change will be calculated.' : '');
    }
    function selectedInvoices() {
        return ['invoice-earlier', 'invoice-later'].map(id => history.find(s => s.id === $(id).value));
    }
    function refreshComparisonDownload() {
        $('download-invoice-comparison').disabled = busy || InvoiceHistory.comparisonCSV(...selectedInvoices()) === null;
    }
    function renderInvoiceDelta() {
        const [earlier, later] = selectedInvoices();
        refreshComparisonDownload();
        const block = InvoiceHistory.comparisonBlock(earlier, later);
        const messages = {
            missing: 'Choose an earlier and a later invoice to see the change.',
            'same-month': 'Both selections are from the same invoice month. Choose a different month.',
            order: 'The earlier invoice comes after the later invoice. Swap the two selections.',
            scope: 'The billing scopes have different labels. Choose two months saved under the same account and document scope.',
            account: 'These CSVs identify different billing accounts. No change was calculated.',
            'unsupported-currency': 'At least one saved month uses a currency that Atlas cannot compare. The saved data is unchanged. Choose different months or verify the currency in the source files.',
            currency: 'The currencies differ. Choose two months with the same currency; Atlas does not convert them.',
            basis: 'One month uses billed costs and the other uses effective costs. Choose two with the same cost basis.',
            'unknown-credits': 'The credit treatment is unknown for at least one month. Reimport that month and confirm its treatment only if you know it.',
            credits: 'One month includes credits and the other does not. Choose two months that treat credits the same way.',
        };
        const delta = InvoiceHistory.compare(earlier, later);
        $('invoice-delta').textContent = history.length < 2 ? 'Save another invoice month to compare.'
            : block ? messages[block]
            : `Change from ${invoiceMonthLabel(earlier.month)} (${formatInvoice(earlier.total, earlier.currency)}) to ${invoiceMonthLabel(later.month)} (${formatInvoice(later.total, later.currency)}): ${formatInvoice(delta, later.currency, 'exceptZero')}.`
                + (InvoiceHistory.knownAccount(earlier) && InvoiceHistory.knownAccount(later)
                    ? ' CSV account IDs match; document scope is still user-declared.' : ' Comparison relies on your declared scope.');
    }
    function renderInvoiceHistory(summaries) {
        history = [...summaries].sort((a, b) => a.month.localeCompare(b.month) || a.series.localeCompare(b.series));
        $('invoice-series-names').replaceChildren(...[...new Set(history.map(s => s.series))].map(series => {
            const option = node('option'); option.value = series; return option;
        }));
        $('invoice-history-status').textContent = history.length ? `${history.length} saved invoice month${history.length === 1 ? '' : 's'}.` : 'No invoice months saved in this browser yet.';
        $('invoice-compare').hidden = !history.length;
        const compareIds = ['invoice-earlier', 'invoice-later'];
        let [earlier, later] = compareIds.map(id => {
            const entry = history.find(s => InvoiceHistory.slot(s) === chosenInvoiceSlots.get(id));
            if (!entry) chosenInvoiceSlots.delete(id);
            return entry;
        });
        if (!earlier && !later) {
            for (let i = history.length - 1; i > 0 && !earlier; i--) {
                const candidate = history[i];
                earlier = history.findLast(s => InvoiceHistory.compare(s, candidate) !== null);
                if (earlier) later = candidate;
            }
        } else if (!earlier) {
            earlier = history.findLast(s => InvoiceHistory.compare(s, later) !== null);
        } else if (!later) {
            later = history.findLast(s => InvoiceHistory.compare(earlier, s) !== null);
        }
        compareIds.forEach((id, index) => {
            const select = $(id);
            select.replaceChildren(...history.map(s => {
                const option = node('option', `${invoiceMonthLabel(s.month)} · ${s.series} · ${s.currency} · ${InvoiceHistory.treatments[s.credits]}`);
                option.value = s.id; return option;
            }));
            const selected = index ? later || history.at(-1) : earlier || history[0];
            if (selected) select.value = selected.id;
        });
        $('invoice-rows').replaceChildren(...history.slice().reverse().map(s => {
            const row = node('tr');
            [s.series, invoiceMonthLabel(s.month), formatInvoice(s.total, s.currency), `${s.basis} · ${InvoiceHistory.treatments[s.credits]}`]
                .forEach(text => row.append(node('td', text)));
            const cell = node('td'), remove = node('button', 'Remove', 'secondary');
            remove.type = 'button';
            remove.setAttribute('aria-label', `Remove ${invoiceMonthLabel(s.month)} for ${s.series}`);
            remove.onclick = () => action('Updating local invoice history…', async () => {
                if (!confirm(`Remove ${invoiceMonthLabel(s.month)} for ${s.series} from this browser? Your current dashboard report will not change.`)) return;
                const result = await ReportStore.deleteMonth(s.id);
                renderInvoiceHistory(result.summaries);
                if (result.outcome === 'changed') $('invoice-history-status').textContent = 'That month changed in another tab. Check it and try again.';
            });
            cell.append(remove); row.append(cell);
            return row;
        }));
        renderInvoiceDelta();
    }
    function renderPreview() {
        const result = validation, report = result.report;
        $('acknowledge').checked = false;
        $('validation-badge').textContent = result.ok ? 'READY TO REVIEW' : 'NEEDS CORRECTION';
        $('validation-badge').className = 'badge' + (result.ok ? '' : ' invalid');
        $('validation-summary').textContent = result.ok ? `${result.rowCount.toLocaleString()} billing rows validated. Review totals and warnings before opening your report.` : `${result.errorCount.toLocaleString()} issue(s) found. Your existing report has not changed. Edit mappings or correct the CSV and try again.`;
        $('validation-errors').hidden = result.ok; $('valid-preview').hidden = !result.ok; $('storage-note').hidden = !result.ok;
        tableRows('error-rows', result.errors.map(e => [e.file || 'All files', e.line || '—', e.column || '—', e.message]));
        $('error-limit').textContent = result.errorCount > result.errors.length ? `Showing the first ${result.errors.length} issues.` : '';
        $('warning-list').replaceChildren(...result.warnings.map(w => node('li', w)));
        $('warning-panel').hidden = !result.warnings.length; $('acknowledge-label').hidden = !result.ok || !result.warnings.length;
        renderInvoiceSave(report);
        if (report) {
            const fmt = amount => new Intl.NumberFormat(undefined, report.analysis.currency ? {style: 'currency', currency: report.analysis.currency} : {minimumFractionDigits: 2, maximumFractionDigits: 2}).format(amount);
            $('preview-metrics').replaceChildren();
            for (const [label, value] of [[`Total ${report.analysis.costBasis} cost`, fmt(report.TotalBilledCost)], ['Billing rows', report.analysis.rowCount.toLocaleString()], ['Currency', report.analysis.currency || 'Unspecified']]) {
                const card = node('div', null, 'metric'); card.append(node('span', label), node('strong', value)); $('preview-metrics').append(card);
            }
            const entities = report.analysis.focusEntities || [];
            $('focus-entities').hidden = !entities.length;
            tableRows('focus-entity-rows', entities.map(e => [e.role, e.kind === 'named' ? e.label : e.kind === 'other' ? 'Other named entities' : 'No label supplied', BillingFormat.entityCost(e, report.analysis.currency, fmt)]));
            const period = report.analysis.usagePeriod;
            $('preview-period').textContent = `Observed usage: ${period.start || 'Unknown start'} → ${period.end || 'Unknown end'}${period.complete ? '' : ' (incomplete)'}.`;
            tableRows('source-rows', report.analysis.sources.map(s => [s.file, BillingImport.FORMATS[s.schema], s.rows.toLocaleString(), fmt(Number(s.sourceCostTotal)), s.costBasis]));
            const r = report.analysis.reconciliation;
            const rounding = BillingFormat.roundingDifference(r, report.analysis.currency);
            $('reconciliation').textContent = `Source sum: ${fmt(r.sourceTotal)} · Report sum: ${fmt(r.reportTotal)} · Rounding difference: ${rounding}. This checks imported amounts, not completeness against your cloud invoice.`;
            tableRows('service-rows', report.services.slice(0, 8).map(s => [s.ServiceCategory, fmt(s.BilledCost)]));
            tableRows('allocation-rows', [['Product', fmt(report.allocation.unallocatedProductCost)], ['Platform / team', fmt(report.allocation.unallocatedPlatformCost)], ['Environment', fmt(report.allocation.unallocatedEnvironmentCost)]]);
        } buttons();
    }
    $('billing-files').onchange = e => { choose(e.target.files); e.target.value = ''; };
    const drop = $('drop-zone');
    drop.ondragover = e => { e.preventDefault(); if (!busy) drop.classList.add('dragging'); };
    drop.ondragleave = () => drop.classList.remove('dragging');
    drop.ondrop = e => { e.preventDefault(); drop.classList.remove('dragging'); choose(e.dataTransfer.files); };
    $('read-files').onclick = () => action('Reading files and detecting columns…', async () => {
        prepared = await ask('prepare', {files: selected, delimiter: $('delimiter').value === 'tab' ? '\t' : $('delimiter').value});
        configs = prepared.map(f => structuredClone(f.detected)); validation = null; renderMappings(); showStep(2);
    });
    $('validate').onclick = () => action('Validating every billing row and calculating your preview…', async () => {
        validation = await ask('validate', {configs, currency: $('currency-assumption').value}); renderPreview(); showStep(3);
    });
    $('currency-assumption').oninput = () => { validation = null; buttons(); };
    $('back-files').onclick = () => { resetError(); validation = null; showStep(1); buttons(); };
    $('back-mappings').onclick = () => { resetError(); validation = null; showStep(2); buttons(); };
    $('acknowledge').onchange = buttons;
    $('invoice-series').oninput = buttons;
    $('invoice-parts').onchange = () => { updatePartsHelp(); buttons(); };
    for (const id of ['invoice-earlier', 'invoice-later']) {
        $(id).onchange = () => {
            const selected = history.find(s => s.id === $(id).value);
            if (selected) chosenInvoiceSlots.set(id, InvoiceHistory.slot(selected));
            renderInvoiceDelta();
        };
    }
    $('save-invoice-button').onclick = () => action('Saving the invoice summary in this browser…', async () => {
        if (!canAccept() || !invoiceEligible(validation.report) || !hasPartsConfirmation(validation.report)) return;
        const report = validation.report, series = $('invoice-series').value, credits = $('invoice-credits').value;
        const partsRelationship = $('invoice-parts').value;
        const snapshot = InvoiceHistory.snapshotFor(report, series, credits, partsRelationship);
        const accountMarker = validation.hasInvoiceAccount
            ? await ask('invoice-account-marker', {key: await ReportStore.invoiceAccountKey(), series: snapshot.series}) : undefined;
        let result = await ReportStore.saveMonth(report, series, credits, undefined, partsRelationship, accountMarker);
        if (result.outcome === 'confirm') {
            const older = result.summaries.find(s => InvoiceHistory.slot(s) === InvoiceHistory.slot(snapshot));
            if (confirm(`Replace ${invoiceMonthLabel(snapshot.month)} for ${snapshot.series}: ${formatInvoice(older.total, older.currency)} → ${formatInvoice(snapshot.total, snapshot.currency)}? Other months will not change.`)) {
                result = await ReportStore.saveMonth(report, series, credits, older.id, partsRelationship, accountMarker);
            } else result.outcome = 'cancelled';
        }
        renderInvoiceHistory(result.summaries);
        const message = {
            saved: 'Invoice month saved. Your current dashboard report did not change.',
            replaced: 'Invoice month replaced. Other months and your current dashboard report did not change.',
            unchanged: 'This summary is already saved. Nothing was added.',
            cancelled: 'Replacement cancelled. The saved invoice did not change.',
            incompatible: 'That scope and month already has a different currency, cost basis, or credit treatment. Nothing changed. Use a distinct scope for different reports or remove an incorrect saved month first.',
            'account-mismatch': 'This scope label is already used by a different billing account. Nothing changed. Use a distinct label.',
            'account-required': 'This correction has no complete account ID but the saved month does. Nothing changed. Use a correction with the same account ID or save under a different label.',
            full: 'History is full (120 months). Remove a saved month before adding another.',
            confirm: 'The saved month changed in another tab. Review it before replacing it.',
            changed: 'The saved month changed in another tab. Review it before replacing it.',
        };
        $('invoice-save-status').textContent = message[result.outcome];
        $('invoice-save-status').hidden = false;
    });
    function download(content, type, filename) {
        const url = URL.createObjectURL(new Blob([content], {type}));
        const anchor = node('a'); anchor.href = url; anchor.download = filename; document.body.append(anchor); anchor.click(); anchor.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    $('download-invoice-comparison').onclick = () => {
        if (busy) return;
        const csv = InvoiceHistory.comparisonCSV(...selectedInvoices());
        if (csv !== null) download(csv, 'text/csv;charset=utf-8', 'atlas-invoice-comparison.csv');
    };
    $('download-report').onclick = () => {
        if (!canAccept()) return;
        download(JSON.stringify(validation.report, null, 2), 'application/json', 'report_data.json');
    };
    $('open-report').onclick = () => action('Saving your accepted report in this browser…', async () => {
        if (!canAccept()) return;
        await ReportStore.save(validation.report); location.href = 'dashboard.html?source=import';
    });
    ReportStore.getHistory().then(renderInvoiceHistory, error => { $('invoice-history-status').textContent = error.message; });
    if (!window.Worker || !window.crypto?.subtle) showError('Use a current browser over HTTPS (or localhost) to import billing files.');
    buttons();
})();
