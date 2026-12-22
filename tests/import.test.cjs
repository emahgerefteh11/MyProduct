const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const vm = require('node:vm');
const B = require('../billing_import.js');
const root = path.join(__dirname, '..');

function source(text, name = 'billing.csv', delimiter = ',') {
    return {name, delimiter, sha256: crypto.createHash('sha256').update(text).digest('hex'), ...B.parseCSV(text, delimiter)};
}
function check(text, {currency = '', config, delimiter = ','} = {}) {
    const file = source(text, 'billing.csv', delimiter);
    return B.validate([file], [config || B.detect(file.headers)], currency);
}
const csv = values => values.map(v => '"' + String(v).replaceAll('"', '""') + '"').join(',');

test('CSV supports BOM, CRLF, quoted delimiters, escaped quotes and physical line numbers', () => {
    const result = B.parseCSV('\uFEFFCost,Product\r\n1,"Name, with ""quotes"""\r\n2,"two\nlines"\r\n3,last\r\n');
    assert.deepEqual(result.headers, ['Cost', 'Product']);
    assert.equal(result.records[0].cells[1], 'Name, with "quotes"');
    assert.equal(result.records[1].cells[1], 'two\nlines');
    assert.equal(result.records[2].line, 5);
});
test('CSV rejects empty, ambiguous, and malformed inputs', () => {
    for (const text of ['', 'Cost,Product\n', 'Cost,cost\n1,2', ',Product\n1,x', 'Cost,Product\n1,"x', 'Cost,Product\n1,"x"oops', 'Cost,Product\n1,x"y']) assert.throws(() => B.parseCSV(text));
    assert.equal(check('Cost;Product\n12;app', {delimiter: ';'}).report.TotalBilledCost, 12);
    assert.equal(check('Cost\tProduct\n12\tapp', {delimiter: '\t'}).report.products[0].Product, 'app');
});
test('detects AWS, Azure, GCP, FOCUS and custom headers', () => {
    assert.equal(B.detect(['lineItem/UnblendedCost']).format, 'aws');
    assert.equal(B.detect(['CostInBillingCurrency', 'ResourceId']).format, 'azure');
    assert.equal(B.detect(['cost', 'service.description']).format, 'gcp');
    assert.equal(B.detect(['EffectiveCost', 'ProviderName']).costBasis, 'effective');
    assert.equal(B.detect(['Amount', 'Team']).format, 'custom');
});
test('AWS native tags, provider, decimal costs, and credits reach the report', () => {
    const result = check('lineItem/UnblendedCost,lineItem/ProductCode,resourceTags/user:Product,resourceTags/user:Platform,resourceTags/user:Environment,lineItem/CurrencyCode\n0.1,AmazonEC2,checkout,commerce,production,USD\n0.2,AmazonEC2,checkout,commerce,production,USD\n-0.05,AmazonS3,checkout,commerce,production,USD');
    assert.equal(result.ok, true);
    assert.equal(result.report.TotalBilledCost, .25);
    assert.equal(result.report.analysis.sources[0].sourceCostTotal, '0.25');
    assert.equal(result.report.platforms[0].products[0].providers[0].ProviderName, 'aws');
    assert.equal(result.report.environments[0].Environment, 'prod');
    assert.equal(result.report.services[0].ServiceCategory, 'Compute/VM');
    assert.equal(result.report.allocation.unallocatedProductCost, 0);
    assert.equal(result.report.sampleData, false);
});
test('Azure tags and GCP key/value label arrays are attributed without name inference', () => {
    const azure = check('Cost,ResourceId,Tags\n' + csv([2, '/subscriptions/id/resourceGroups/team/providers/Microsoft.Compute/virtualMachines/vm', JSON.stringify({Product: 'api', Platform: 'core'})]));
    assert.equal(azure.report.products[0].Product, 'api');
    assert.equal(azure.report.providers[0].ProviderName, 'azure');
    assert.equal(azure.report.platforms[0].Platform, 'core');
    const gcp = check('Cost,ServiceDescription,Labels\n' + csv([3, 'Cloud Storage', 'project:labels:' + JSON.stringify([{key:'product', value:'media'}])]));
    assert.equal(gcp.report.products[0].Product, 'media');
    assert.equal(gcp.report.services[0].ServiceCategory, 'Object Storage');
    assert.match(gcp.warnings.join(' '), /Credits.*not applied/);
});
test('FOCUS reads provider values and preserves effective-only cost basis', () => {
    const result = check('EffectiveCost,ProviderName,ServiceCategory,BillingCurrency\n42,Google Cloud,Database,EUR');
    assert.equal(result.report.analysis.costBasis, 'effective');
    assert.equal(result.report.providers[0].ProviderName, 'gcp');
    assert.equal(result.report.analysis.currency, 'EUR');
    assert.equal(result.report.analysis.sources[0].costColumn, 'EffectiveCost');
});
test('GCP invoice month is explicit, never inferred from earlier usage', () => {
    const header = 'invoice.month,Cost,currency,service.description,usage_start_time,usage_end_time\n';
    const late = '202610,30,USD,Cloud Storage,2026-09-29,2026-09-30';
    const regular = '202610,70,USD,Compute Engine,2026-10-01,2026-10-02';
    const result = check(header + [late, regular].join('\n'));
    assert.equal(result.report.analysis.invoiceMonth, '202610');
    assert.equal(result.report.analysis.usagePeriod.start, '2026-09-29T00:00:00.000Z');
    assert.equal(result.report.TotalBilledCost, 100);
    for (const notOctober of ['202611', '', '202613']) {
        const aggregate = check(header + late + '\n' + regular.replace('202610', notOctober));
        assert.equal(aggregate.report.analysis.invoiceMonth, null);
        assert.match(aggregate.warnings.join(' '), /not a billing-month snapshot/);
    }
    const native = source(header + late, 'oct.csv');
    const noMonth = source('Cost,currency,service.description\n70,USD,Compute Engine', 'other.csv');
    const combined = B.validate([native, noMonth], [B.detect(native.headers), B.detect(noMonth.headers)]);
    assert.equal(combined.report.analysis.invoiceMonth, null);
    assert.equal(combined.report.TotalBilledCost, 100);
});

test('custom mappings change the amount and allocation used in the preview', () => {
    const file = source('Charge,Owner,Group,Money\n19.95,orders,retail,GBP');
    const config = B.detect(file.headers);
    assert.equal(B.validate([file], [config]).ok, false);
    Object.assign(config.mapping, {cost:'Charge', product:'Owner', platform:'Group', currency:'Money'});
    config.provider = 'aws';
    const result = B.validate([file], [config]);
    assert.equal(result.report.TotalBilledCost, 19.95);
    assert.equal(result.report.products[0].Product, 'orders');
    assert.equal(result.report.analysis.sources[0].columnMapping.platform, 'Group');
});
test('invalid and non-finite costs include filename, physical row and column, and block report creation', () => {
    for (const value of ['NaN', 'Infinity', '1e999', '$20', '1,000', '', '9007199254740991']) {
        const result = check('Cost,Product\n' + csv([value, 'api']));
        assert.equal(result.ok, false, value);
        assert.equal(result.report, null);
        assert.equal(result.errors[0].file, 'billing.csv');
        assert.equal(result.errors[0].line, 2);
        assert.equal(result.errors[0].column, 'Cost');
    }
});
test('row-width mismatches and backwards periods prevent acceptance', () => {
    assert.match(check('Cost,Product\n1,x,extra').errors[0].message, /Expected 2 columns/);
    assert.match(check('Cost,Product\n1').errors[0].message, /found 1/);
    const result = check('Cost,UsageStartDate,UsageEndDate\n1,2026-02-02,2026-02-01');
    assert.equal(result.ok, false);
    assert.match(result.errors[0].message, /end is before/);
});
test('known and unknown currencies only combine with an explicit compatible assumption', () => {
    const text = 'Cost,Currency\n1,USD\n2,';
    assert.equal(check(text).ok, false);
    assert.equal(check(text, {currency:'USD'}).report.TotalBilledCost, 3);
    assert.equal(check(text, {currency:'EUR'}).ok, false);
    assert.equal(check('Cost,Currency\n1,EUR', {currency:'USD'}).report.analysis.currency, 'EUR');
    assert.equal(check('Cost\n1').report.analysis.currency, null);
    assert.equal(check('Cost\n1', {currency:'dollars'}).ok, false);
    assert.equal(check('Cost,Currency\n1,US$').ok, false);
});
test('different source currencies, mixed cost bases and renamed duplicate files are rejected', () => {
    const a = source('BilledCost,BillingCurrency\n1,USD', 'a.csv');
    const b = source('EffectiveCost,BillingCurrency\n2,USD', 'b.csv');
    assert.equal(B.validate([a,b], [B.detect(a.headers),B.detect(b.headers)]).ok, false);
    const duplicate = {...a, name:'renamed.csv'};
    assert.match(B.validate([a,duplicate], [B.detect(a.headers),B.detect(a.headers)]).errors[0].message, /identical contents/);
    assert.equal(check('Cost,Currency\n1,USD\n1,GBP').ok, false);
});
test('canonical FOCUS cost columns cannot be relabeled to combine incompatible amounts', () => {
    const effective = source('eFfEcTiVeCoSt,BilledCost,BillingCurrency\n75,70,USD', 'effective.csv');
    const billed = source('BilledCost,BillingCurrency\n25,USD', 'billed.csv');
    const a = B.detect(effective.headers);
    a.mapping.cost = effective.headers[0];
    const b = B.detect(billed.headers);
    const wrong = B.validate([effective, billed], [a, b]);
    assert.equal(wrong.report, null);
    assert.match(wrong.errors[0].message, /requires the effective cost basis/);
    const wrongBilled = B.validate([billed], [{...b, costBasis: 'effective'}]);
    assert.equal(wrongBilled.report, null);
    assert.match(wrongBilled.errors[0].message, /requires the billed cost basis/);
    const twoBilled = B.validate([effective, billed], [B.detect(effective.headers), b]);
    assert.equal(twoBilled.report.TotalBilledCost, 95);
    assert.equal(twoBilled.report.analysis.costBasis, 'billed');
    const twoEffective = B.validate([effective, source('EffectiveCost,BillingCurrency\n3,USD')], [
        {...a, costBasis: 'effective'}, B.detect(['EffectiveCost', 'BillingCurrency']),
    ]);
    assert.equal(twoEffective.report.TotalBilledCost, 78);
    assert.equal(twoEffective.report.analysis.costBasis, 'effective');
    const custom = source('Amount,BillingCurrency\n12,USD');
    const manual = {...B.detect(custom.headers, 'focus'), costBasis: 'effective'};
    manual.mapping.cost = 'Amount';
    assert.equal(B.validate([custom], [manual]).report.analysis.costBasis, 'effective');
});

test('unallocated dimensions, unknown providers and malformed tags remain visible', () => {
    const result = check('Cost,Tags,Provider,ResourceId\n' + csv([10,'{invalid','unrecognized-cloud','resource-myteam-myapp-prod-001']));
    assert.equal(result.report.products[0].Product, 'UnTagged');
    assert.equal(result.report.allocation.unallocatedProductCost, 10);
    assert.equal(result.report.allocation.unallocatedPlatformCost, 10);
    assert.equal(result.report.providers[0].ProviderName, 'unknown');
    assert.match(result.warnings.join(' '), /tags could not be parsed/);
    assert.match(result.warnings.join(' '), /unknown provider/);
    assert.equal(result.report.resourceNames[0].ResourceName, 'resource-myteam-myapp-prod-001');
});
test('missing or invalid dates warn; observed periods never claim missing coverage', () => {
    assert.equal(B.dateOf('2026-02-30'), null);
    assert.equal(B.dateOf('02/28/2026'), '2026-02-28T00:00:00.000Z');
    assert.equal(B.dateOf('not a date'), null);
    const partial = check('Cost,UsageStartDate,UsageEndDate\n1,2026-01-01,2026-01-02\n1,,2026-01-03');
    assert.equal(partial.report.analysis.usagePeriod.complete, false);
    const complete = check('Cost,UsageStartDate,UsageEndDate\n1,2026-01-01,2026-01-02');
    assert.equal(complete.report.analysis.usagePeriod.complete, true);
    assert.equal(complete.report.analysis.billingPeriod.complete, false);
});
test('currency precision applies consistently to totals, allocations, inventory and unrounded shares', () => {
    const report = check('BilledCost,BillingCurrency,Product,Platform,ServiceName,ResourceId\n' +
        '1.2344,KWD,Payments,core,S3,bucket\n' +
        '-0.0005,KWD,,core,EC2,').report;
    assert.equal(report.TotalBilledCost, 1.234);
    assert.equal(report.analysis.sources[0].sourceCostTotal, '1.2339');
    assert.equal(report.analysis.reconciliation.difference, 0.0001);
    assert.equal(report.allocation.unallocatedProductCost, -0.001);
    assert.equal(report.resourceInventory[0].cost, 1.234);
    assert.equal(report.resourceInventorySummary.unidentifiedCost, -0.001);
    assert.equal(report.platforms[0].products.find(p => p.Product === 'Payments').BilledCost, 1.234);

    const yen = check('BilledCost,BillingCurrency,Product,Platform,ServiceName\n0.49,JPY,Payments,core,S3').report;
    assert.equal(yen.TotalBilledCost, 0);
    assert.equal(yen.products[0].services[0].pctOfTotal, 100);
    assert.equal(yen.platforms[0].products[0].pctOfPlatform, 100);
    assert.equal(check('Cost\n1.2344', {currency: 'KWD'}).report.TotalBilledCost, 1.234);
    for (const currency of ['', 'USD', 'ZZZ']) {
        assert.equal(check('Cost\n1.2344', {currency}).report.TotalBilledCost, 1.23);
    }
    assert.equal(check('Cost,Currency\n9007199254741,KWD').ok, false);
});

test('reconciliation retains an exact signed delta even beyond numeric display precision', () => {
    for (const [cost, currency, exact, numeric] of [
        ['1.2344', 'KWD', '-0.0004', -0.0004],
        ['10.49', 'JPY', '-0.49', -0.49],
        ['1.2344', 'USD', '-0.0044', -0.0044],
        ['1.2300', 'USD', '0', 0],
        ['1.2299999999', 'USD', '0.0000000001', 0],
        ['1e-324', 'USD', '-0.' + '0'.repeat(323) + '1', 0],
    ]) {
        const {reconciliation} = check(`BilledCost,BillingCurrency\n${cost},${currency}`).report.analysis;
        assert.equal(reconciliation.exactDifference, exact);
        assert.equal(reconciliation.difference, numeric);
    }
});

test('sub-cent decimals accumulate before rounding and negative credits remain intact', () => {
    const result = check('Cost\n0.004\n0.004\n0.004\n-0.001');
    assert.equal(result.report.analysis.reconciliation.sourceTotal, .011);
    assert.equal(result.report.TotalBilledCost, .01);
    assert.equal(result.report.analysis.reconciliation.difference, -.001);
    assert.equal(check('Cost\n-0.005').report.TotalBilledCost, -.01);
});
test('hostile keys are plain data, and validation output is JSON serializable', () => {
    const result = check('Cost,Product,Platform\n1,__proto__,constructor\n2,<img src=x onerror=alert(1)>,constructor');
    assert.equal(result.report.TotalBilledCost, 3);
    assert.equal(result.report.platforms[0].Platform, 'constructor');
    assert.doesNotThrow(() => JSON.stringify(result));
    assert.equal({}.polluted, undefined);
});
test('large cancelling amounts cannot hide an unsafe group total', () => {
    const result = check('Cost,Product\n90000000000000,a\n90000000000000,a\n-90000000000000,b\n-90000000000000,b');
    assert.equal(result.ok, false);
    assert.match(result.errors[0].message, /too large/);
});
test('multiple files match the existing AWS/GCP fixture total', () => {
    const files = ['mock_aws_cur_iaas_heavy_named20251122.csv', 'mock_gcp_billing.csv'].map(name => source(fs.readFileSync(path.join(root,name),'utf8'),name));
    const result = B.validate(files, files.map(f => B.detect(f.headers)), 'USD');
    assert.equal(result.ok, true);
    assert.equal(result.report.TotalBilledCost, 233951.95);
    assert.equal(result.report.analysis.rowCount, 1203);
    assert.equal(result.report.analysis.sources[0].sha256.length, 64);
    assert.equal(result.report.analysis.sourceCount, 2);
    assert.match(result.warnings.join(' '), /overlapping billing rows/);
});
test('validation bounds error output without hiding the total failure count', () => {
    const result = check('Cost,Product\n' + Array(120).fill('nope,app').join('\n'));
    assert.equal(result.errorCount, 120);
    assert.equal(result.errors.length, 100);
    assert.equal(result.report, null);
});
test('worker reads original bytes, fingerprints sources, and rejects corrupt or oversized files', async () => {
    const messages = [];
    const context = vm.createContext({BillingImport:B, TextDecoder, crypto:crypto.webcrypto, importScripts(){}, self:{postMessage:m=>messages.push(m)}});
    vm.runInContext(fs.readFileSync(path.join(root,'billing_worker.js'),'utf8'),context);
    const content = Buffer.from('\uFEFFCost,Product\n1,app');
    const file = {name:'a.csv',size:content.length,arrayBuffer:async()=>content};
    await context.self.onmessage({data:{id:1,type:'prepare',files:[file],delimiter:','}});
    assert.equal(messages[0].result[0].rows, 1);
    await context.self.onmessage({data:{id:2,type:'validate',configs:[messages[0].result[0].detected],currency:'USD'}});
    assert.equal(messages[1].result.report.analysis.sources[0].sha256, crypto.createHash('sha256').update(content).digest('hex'));
    await context.self.onmessage({data:{id:3,type:'prepare',files:[{...file,size:B.LIMITS.bytes+1}],delimiter:','}});
    assert.match(messages[2].error,/20 MiB/);
    await context.self.onmessage({data:{id:4,type:'validate',configs:[],currency:''}});
    assert.match(messages[3].error,/first/);
    await context.self.onmessage({data:{id:5,type:'prepare',files:[{...file,arrayBuffer:async()=>Buffer.from([0xff])}],delimiter:','}});
    assert.match(messages[4].error,/a.csv/);
});

test('nullable FOCUS tags preserve other ownership fields and never infer an owner', () => {
    const result = check('BilledCost,BillingCurrency,ProviderName,Tags\n' + [
        csv([20, 'USD', 'AWS', 'null']),
        csv([30, 'USD', 'AWS', JSON.stringify({Product: 'Payments', Platform: null, Environment: 'prod'})]),
    ].join('\n'));
    assert.equal(result.report.TotalBilledCost, 50);
    assert.equal(result.report.products.find(p => p.Product === 'Payments').BilledCost, 30);
    assert.equal(result.report.allocation.unallocatedProductCost, 20);
    assert.equal(result.report.allocation.unallocatedPlatformCost, 50);
    assert.equal(result.report.analysis.sources[0].invalidTagRows, 0);
    assert.doesNotMatch(result.warnings.join(' '), /tags could not be parsed|ownership tags have conflicting/);
});

test('case-folded ownership conflicts do not depend on key order or override explicit ownership', () => {
    for (const tags of [
        {Product: 'First', product: 'Second', Platform: 'core', platform: 'core', Environment: null},
        {product: 'Second', Product: 'First', platform: 'core', Platform: 'core', Environment: null},
    ]) {
        const result = check('BilledCost,BillingCurrency,ProviderName,Product,Tags\n' + [
            csv([10, 'USD', 'AWS', '', JSON.stringify(tags)]),
            csv([-3, 'USD', 'AWS', 'Reviewed', JSON.stringify(tags)]),
        ].join('\n'));
        assert.equal(result.report.TotalBilledCost, 7);
        assert.equal(result.report.allocation.unallocatedProductCost, 10);
        assert.equal(result.report.allocation.unallocatedPlatformCost, 0);
        assert.equal(result.report.products.find(p => p.Product === 'Reviewed').BilledCost, -3);
        assert.equal(result.report.analysis.sources[0].ambiguousAllocationTagRows, 2);
        assert.equal(result.report.analysis.sources[0].invalidTagRows, 0);
        assert.match(result.warnings.join(' '), /ownership tags have conflicting/);
    }
});

test('GCP invoice history distinguishes before-credit, net, unknown, and inconsistently marked totals', () => {
    const history = require('../report_store.js');
    const indexed = month => `invoice.month,Cost,currency,service.description\n${month},130,USD,Compute Engine`;
    const projected = (month, total, marker = 'net_with_credits') =>
        `invoice.month,Cost,currency,service.description,AtlasGcpCostBasis\n${month},${total},USD,Compute Engine,${marker}`;
    const make = (csvText, declaration) => history.snapshotFor(check(csvText).report, '  Production  ', declaration);
    const raw = make(indexed('202610'), 'before_credits'), net = make(projected('202611', 100));
    assert.equal(raw.total, '130');
    assert.equal(raw.credits, 'before_credits');
    assert.equal(net.credits, 'net_with_credits');
    assert.equal(history.compare(raw, net), null);
    assert.equal(history.compare(make(indexed('202610')), net), null);
    assert.equal(history.compare(make(projected('202610', 105)), net), '-5');
    assert.equal(history.compare(make(projected('202610', -0.15)), make(projected('202611', .1))), '0.25');
    assert.equal(history.compare({...raw, series: 'Other account'}, {...raw, month: '202611'}), null);
    assert.equal(history.compare({...raw, currency: 'EUR'}, {...raw, month: '202611'}), null);
    assert.equal(history.compare({...raw, basis: 'effective'}, {...raw, month: '202611'}), null);
    assert.equal(history.compare(net, net), null);
    const conflict = make(projected('202610', 100) + '\n202610,30,USD,Cloud Storage,before_credits', 'net_with_credits');
    assert.equal(conflict.credits, 'unknown');
    const otherColumn = source('invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,Other\n202610,100,USD,Compute Engine,net_with_credits,130');
    const mapping = B.detect(otherColumn.headers);
    mapping.mapping.cost = 'Other';
    const remapped = B.validate([otherColumn], [mapping]).report;
    assert.equal(remapped.analysis.gcpCreditTreatment, 'unverified');
    assert.equal(history.snapshotFor(remapped, 'Production', 'net_with_credits').credits, 'unknown');
    const assumed = check(projected('202610', 100).replace(',USD,', ',,'), {currency: 'USD'}).report;
    assert.throws(() => history.snapshotFor(assumed, 'Production'), /every row/);
});

test('invoice history recognizes current and historical denominations without changing standalone imports', () => {
    const history = require('../report_store.js');
    const report = (month, amount, currency) => check(
        `invoice.month,Cost,currency,service.description,AtlasGcpCostBasis\n${month},${amount},${currency},Compute Engine,net_with_credits`
    ).report;
    for (const [currency, total, delta] of [
        ['USD', '100.12', '5.10'], ['JPY', '100', '5'],
        ['KWD', '100.123', '5.100'], ['BGN', '100.12', '5.10'],
    ]) {
        const october = history.snapshotFor(report('202610', 100.1234, currency), 'Scope');
        const november = history.snapshotFor(report('202611', 105.2234, currency), 'Scope');
        assert.equal(october.currency, currency);
        assert.equal(october.total, total);
        assert.equal(history.compare(october, november), delta);
    }
    for (const currency of ['ZZZ', 'XXX', 'XTS']) {
        const unknown = report('202610', 100.1234, currency);
        assert.equal(unknown.analysis.currency, currency);
        assert.equal(unknown.analysis.invoiceTotal, '100.12');
        assert.throws(() => history.snapshotFor(unknown, 'Scope'), /History cannot save/);
    }
    const historical = history.snapshotFor(report('202610', 100, 'BGN'), 'Scope');
    const current = history.snapshotFor(report('202611', 120, 'EUR'), 'Scope');
    assert.equal(history.comparisonBlock(historical, current), 'currency');
    for (const currency of ['ZZZ', 'XXX', 'XTS']) {
        const legacy = Object.freeze({...historical, currency});
        const legacyLater = Object.freeze({...legacy, month: '202611', total: '110'});
        assert.equal(history.comparisonBlock(legacy, legacyLater), 'unsupported-currency');
        assert.equal(history.compare(legacy, legacyLater), null);
        assert.equal(history.comparisonCSV(legacy, legacyLater), null);
        assert.equal(legacy.currency, currency);
        assert.equal(legacy.total, '100');
    }
    assert.equal(history.comparisonCSV(historical, current), null);
});

test('GCP history blocks known mixed accounts without persisting their identifiers', () => {
    const history = require('../report_store.js');
    const header = 'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,billing_account_id';
    const csvFor = (cost, account) => `${header}\n202610,${cost},USD,Compute Engine,net_with_credits,${account}`;
    const partA = source(csvFor(75, 'fictional-account-a'), 'part-a.csv');
    const partB = source(csvFor(25, 'fictional-account-b'), 'part-b.csv');
    const result = B.validate([partA, partB], [B.detect(partA.headers), B.detect(partB.headers)]);
    assert.equal(result.report.TotalBilledCost, 100);
    assert.equal(result.report.analysis.invoiceMonth, '202610');
    assert.equal(result.report.analysis.gcpMixedBillingAccounts, true);
    assert.match(result.warnings.join(' '), /Multiple Google Cloud billing accounts/);
    assert.doesNotMatch(JSON.stringify(result.report), /fictional-account/);
    assert.throws(() => history.snapshotFor(result.report, 'Production'), /Separate Google Cloud billing accounts/);
    for (const second of ['FICTIONAL-ACCOUNT-A', '']) {
        const secondRow = csvFor(25, second).split('\n')[1];
        const eligible = check(csvFor(75, 'fictional-account-a') + '\n' + secondRow).report;
        const saved = history.snapshotFor(eligible, 'Production');
        assert.equal(saved.total, '100');
        assert.doesNotMatch(JSON.stringify(saved), /fictional-account/i);
    }
});

test('GCP multipart invoice history requires explicit confirmation and keeps it out of saved summaries', () => {
    const history = require('../report_store.js');
    const make = (cost, name) => source(
        `invoice.month,Cost,currency,service.description,AtlasGcpCostBasis\n202610,${cost},USD,Compute Engine,net_with_credits`, name);
    const parts = [make(100, 'part-a.csv'), make(5, 'part-b.csv')];
    const report = B.validate(parts, parts.map(f => B.detect(f.headers))).report;
    assert.equal(report.TotalBilledCost, 105);
    assert.throws(() => history.snapshotFor(report, 'Fixture'), /non-overlapping parts/);
    assert.throws(() => history.snapshotFor(report, 'Fixture', undefined, 'true'), /non-overlapping parts/);
    assert.throws(() => history.snapshotFor(report, 'Fixture', undefined, true), /non-overlapping parts/);
    const alternate = source('invoice.month,Cost,currency,service.description,AtlasGcpCostBasis\n' +
        '202610,105,USD,Cloud Storage,net_with_credits', 'alternate.csv');
    const overlap = [make(105, 'complete.csv'), alternate];
    const overlapReport = B.validate(overlap, overlap.map(f => B.detect(f.headers))).report;
    assert.equal(overlapReport.TotalBilledCost, 210);
    assert.throws(() => history.snapshotFor(overlapReport, 'Fixture', undefined, 'overlapping_views'), /just one complete/);
    const snapshot = history.snapshotFor(report, 'Fixture', undefined, 'disjoint_parts');
    assert.deepEqual(snapshot, {series: 'Fixture', month: '202610', currency: 'USD', basis: 'billed',
        credits: 'net_with_credits', total: '105'});
});

test('single Google Cloud CSV label fan-out can overstate components even when net matches', () => {
    const header = 'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,label_key,label_value,cost_type';
    const line = (cost, service, key, value, type) => ['202610', cost, 'USD', service, 'net_with_credits', key, value, type].join(',');
    const charge = line(90, 'Compute Engine', 'product', 'Payments', 'regular');
    const repeatedCharge = line(90, 'Compute Engine', 'environment', 'production', 'regular');
    const adjustment = line(-90, 'Adjustment', 'product', 'Payments', 'adjustment');
    const repeatedAdjustment = line(-90, 'Adjustment', 'environment', 'production', 'adjustment');
    const tax = line(10, 'Tax', '', '', 'tax');
    function reportOf(...lines) {
        const result = check([header, ...lines].join('\n'));
        assert.equal(result.ok, true);
        assert.equal(result.report.analysis.reconciliation.difference, 0);
        return result.report;
    }
    const services = report => Object.fromEntries(report.services.map(s => [s.ServiceCategory, s.BilledCost]));
    assert.equal(reportOf(charge, tax).TotalBilledCost, 100);
    assert.equal(reportOf(charge, repeatedCharge, tax).TotalBilledCost, 190);

    const control = reportOf(charge, adjustment, tax);
    const fanned = reportOf(charge, repeatedCharge, adjustment, repeatedAdjustment, tax);
    assert.equal(control.TotalBilledCost, 10);
    assert.equal(fanned.TotalBilledCost, 10);
    assert.deepEqual(services(control), {'Compute/VM': 90, Adjustment: -90, Tax: 10});
    assert.deepEqual(services(fanned), {'Compute/VM': 180, Adjustment: -180, Tax: 10});

    // Two independently billed charges may have identical projected rows.
    assert.equal(reportOf(charge, charge, tax).TotalBilledCost, 190);
});

test('FOCUS role mapping preserves legacy cloud exports and distinguishes host, seller and issuer', () => {
    for (const [label, provider] of [['Amazon Web Services', 'aws'], ['Microsoft', 'azure'], ['Google Cloud', 'gcp']]) {
        const legacy = check(`BilledCost,BillingCurrency,ProviderName,PublisherName,InvoiceIssuerName\n100,USD,${label},Publisher,${label}`);
        assert.equal(legacy.report.providers[0].ProviderName, provider);
        assert.equal(legacy.report.providers[0].BilledCost, 100);
        assert.doesNotMatch(legacy.warnings.join(' '), /Choose the Cloud provider column explicitly/);
    }
    const modern = source('BilledCost,BillingCurrency,HostProviderName,ServiceProviderName,InvoiceIssuerName\n' +
        '75,USD,Google Cloud,Google Cloud,Google Cloud\n25,USD,Google Cloud,Marketplace seller,Google Cloud');
    const detected = B.detect(modern.headers);
    assert.equal(detected.mapping.provider, '');
    const auto = B.validate([modern], [detected]);
    assert.equal(auto.report.providers[0].ProviderName, 'unknown');
    assert.match(auto.warnings.join(' '), /different roles/);
    const mapped = (file, provider, fallback = 'unknown') => {
        const config = B.detect(file.headers);
        return {...config, provider: fallback, mapping: {...config.mapping, provider}};
    };
    const host = B.validate([modern], [mapped(modern, 'HostProviderName')]).report;
    const seller = B.validate([modern], [mapped(modern, 'ServiceProviderName')]);
    assert.equal(host.providers[0].BilledCost, 100);
    assert.equal(host.analysis.sources[0].focusProviderRole, 'host provider');
    assert.deepEqual(seller.report.providers.map(p => [p.ProviderName, p.BilledCost]), [['gcp', 75], ['unknown', 25]]);
    assert.match(seller.warnings.join(' '), /do not identify the infrastructure host/);
    const tax = source('BilledCost,BillingCurrency,HostProviderName,ServiceProviderName,InvoiceIssuerName\n5,USD,,,Google Cloud', 'tax');
    const taxReport = B.validate([tax], [mapped(tax, 'HostProviderName', 'gcp')]);
    assert.equal(taxReport.report.providers[0].ProviderName, 'unknown');
    assert.match(taxReport.warnings.join(' '), /instead of using the default provider/);
    const mixed = B.validate([modern, tax], [mapped(modern, 'HostProviderName'), mapped(tax, 'InvoiceIssuerName')]);
    assert.equal(mixed.report.TotalBilledCost, 105);
    assert.match(mixed.warnings.join(' '), /provider breakdown mixes roles/);
});

test('mapped FOCUS entities retain labels and blank rows without changing normalized cloud identity', () => {
    const file = source('BilledCost,EffectiveCost,BillingCurrency,ServiceProviderName,ResourceId\n'
        + '75,70,USD,Vercel,platform\n25,20,USD,Database Company,db\n5,4,USD,,tax');
    const config = B.detect(file.headers);
    const validate = (cost, costBasis) => B.validate([file], [{...config, costBasis, mapping: {...config.mapping, provider: 'ServiceProviderName', cost}}]).report;
    const billed = validate('BilledCost', 'billed');
    assert.equal(billed.TotalBilledCost, 105);
    assert.deepEqual(billed.analysis.focusEntities.map(e => [e.role, e.label, e.kind, e.cost]), [
        ['service provider', 'Vercel', 'named', 75], ['service provider', 'Database Company', 'named', 25],
        ['service provider', null, 'missing', 5],
    ]);
    assert.deepEqual(billed.providers.map(p => [p.ProviderName, p.BilledCost]), [['unknown', 105]]);
    assert.ok(billed.resourceInventory.every(e => e.provider === 'unknown'));
    const effective = validate('EffectiveCost', 'effective');
    assert.equal(effective.TotalBilledCost, 94);
    assert.deepEqual(effective.analysis.focusEntities.map(e => e.cost), [70, 20, 4]);
    assert.equal(B.validate([file], [config]).report.analysis.focusEntities, undefined);
    const many = source('BilledCost,BillingCurrency,ServiceProviderName\n' + Array.from({length: 12}, (_, i) => `1,USD,Seller ${i}\n`).join(''));
    const manyConfig = B.detect(many.headers);
    const truncated = B.validate([many], [{...manyConfig, mapping: {...manyConfig.mapping, provider: 'ServiceProviderName'}}]).report;
    assert.equal(truncated.TotalBilledCost, 12);
    assert.equal(truncated.analysis.focusEntities.length, 11);
    assert.deepEqual(truncated.analysis.focusEntities.at(-1), {role: 'service provider', label: null, kind: 'other', cost: 2, rows: 2});
});

test('FOCUS entity subtotals keep signed fractional currency units without changing report rounding', () => {
    for (const [currency, charge, credit, expected] of [['USD', '0.004', '-0.0005', 0.01], ['JPY', '0.49', '-0.05', 1]]) {
        const file = source(`BilledCost,BillingCurrency,ServiceProviderName\n${[1, 2, 3].map(n => `${charge}0,${currency},Seller ${n}`).join('\n')}\n${credit},${currency},Credit`);
        const config = B.detect(file.headers); config.mapping.provider = 'ServiceProviderName';
        const result = B.validate([file], [config]);
        assert.equal(result.ok, true);
        const report = JSON.parse(JSON.stringify(result.report));
        assert.equal(report.TotalBilledCost, expected);
        assert.deepEqual(report.analysis.focusEntities.map(e => [e.cost, e.exactCost]), [[0, charge], [0, charge], [0, charge], [0, credit]]);
    }
});

test('known GCP account mismatches do not compare; redacted summaries remain declared', () => {
    const H = require('../report_store.js');
    const april = {series: 'Atlas', month: '202604', currency: 'USD', basis: 'billed', credits: 'net_with_credits', total: '100', accountMarker: 'a'.repeat(64)};
    const may = {...april, month: '202605', total: '130'};
    assert.equal(H.compare(april, may), '30');
    assert.equal(H.compare(april, {...may, accountMarker: 'b'.repeat(64)}), null);
    assert.equal(H.compare(april, {...may, accountMarker: undefined}), '30');
});

test('GCP comparison CSV contains only selected month totals with validated fields and account evidence', () => {
    const H = require('../report_store.js');
    const earlier = {series: '=not included', id: 'private', month: '202610', currency: 'USD', basis: 'billed',
        credits: 'net_with_credits', total: '130.12', accountMarker: 'a'.repeat(64)};
    const later = {...earlier, month: '202611', total: '105.00'};
    const output = H.comparisonCSV(earlier, later);
    assert.match(output, /202610,202611,USD,billed,net_with_credits,130.12,105.00,-25.12,account_ids_match\r\n$/);
    assert.doesNotMatch(output, /not included|private|aaaaaaaa/);
    assert.match(H.comparisonCSV(earlier, {...later, accountMarker: undefined}), /declared_scope\r\n$/);
    assert.equal(H.comparisonCSV(earlier, {...later, accountMarker: 'b'.repeat(64)}), null);
    assert.equal(H.comparisonCSV(earlier, {...later, total: '=1+2'}), null);
    assert.equal(H.comparisonCSV(earlier, {...later, credits: 'unknown'}), null);
    assert.equal(H.comparisonCSV(later, earlier), null);
});

test('GCP comparison explains incompatible pairs without allowing an export', () => {
    const H = require('../report_store.js');
    const earlier = {series: 'Same scope', month: '202610', currency: 'USD', basis: 'billed',
        credits: 'net_with_credits', total: '100', accountMarker: 'a'.repeat(64)};
    const later = {...earlier, month: '202611', total: '130'};
    const failures = [
        [undefined, 'missing'], [{...later, month: '202610'}, 'same-month'], [{...later, month: '202609'}, 'order'],
        [{...later, series: 'Another scope'}, 'scope'], [{...later, accountMarker: 'b'.repeat(64)}, 'account'],
        [{...later, currency: 'JPY'}, 'currency'], [{...later, basis: 'effective'}, 'basis'],
        [{...later, credits: 'unknown'}, 'unknown-credits'], [{...later, credits: 'before_credits'}, 'credits'],
    ];
    for (const [choice, reason] of failures) {
        assert.equal(H.comparisonBlock(earlier, choice), reason);
        assert.equal(H.compare(earlier, choice), null);
        assert.equal(H.comparisonCSV(earlier, choice), null);
    }
    assert.equal(H.comparisonBlock(earlier, later), null);
    assert.equal(H.compare(earlier, later), '30');
});

{
const signature = /same invoice/i;
const cols = 'BillingCurrency,InvoiceIssuerName,BillingAccountId,InvoiceId,InvoiceDetailId,';
const grain = '"{""ServiceName"":""Compute""}"';
const invoice = (issuer, account) => cols + 'InvoiceDetailGrain,InvoiceIssueStatus,BilledCost\n' +
    ['D1,' + grain + ',Issued,450', 'D2,' + grain + ',Issued,1000', 'D3,' + grain + ',Issued,128.63']
        .map(r => 'USD,' + issuer + ',' + account + ',I-1,' + r).join('\n');
const usage = (issuer, account, rows = ['D1,400', 'D1,50', 'D2,1000']) => cols + 'BilledCost\n' +
    rows.map(r => 'USD,' + issuer + ',' + account + ',I-1,' + r).join('\n');
function validate(...inputs) {
    const files = inputs.map((input, i) => ({
        name: 'sample-' + i + '.csv', delimiter: ',',
        sha256: crypto.createHash('sha256').update(input).digest('hex'), ...B.parseCSV(input, ',')
    }));
    const result = B.validate(files, files.map(f => B.detect(f.headers)), '');
    assert.equal(result.ok, true);
    return result;
}
test('warns on overlapping invoice and usage without changing totals', () => {
    const result = validate(invoice('Issuer A', 'Account A'), usage('Issuer A', 'Account A'));
    assert.equal(result.report.TotalBilledCost, 3028.63);
    assert.match(result.warnings.join('\n'), signature);
    assert.match(result.report.analysis.warnings.join('\n'), signature);
    assert.match(validate(usage('Issuer A', 'Account A'), invoice('Issuer A', 'Account A')).warnings.join('\n'), signature);
});
test('does not warn on different issuer, different account, standalone files, or usage partitions', () => {
    const a = invoice('Issuer A', 'Account A'), u = usage('Issuer A', 'Account A');
    for (const [expected, ...files] of [
        [3028.63, a, usage('Issuer B', 'Account A')],
        [3028.63, a, usage('Issuer A', 'Account B')],
        [3028.63, a, u.replaceAll(',I-1,', ',I-2,')],
        [3028.63, a, u.replaceAll(',D1,', ',D4,').replaceAll(',D2,', ',D5,')],
        [1578.63, a], [1450, u],
        [1450, usage('Issuer A', 'Account A', ['D1,400', 'D1,50']), usage('Issuer A', 'Account A', ['D2,1000'])]
    ]) {
        const result = validate(...files);
        assert.equal(result.report.TotalBilledCost, expected);
        assert.doesNotMatch(result.warnings.join('\n'), signature);
    }
});
}
