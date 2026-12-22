"""Browser acceptance tests. Run separately after installing Playwright Chromium."""
import csv
import faulthandler
import functools
import io
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import unittest
import zipfile

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class BrowserImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(QuietHandler, directory=str(ROOT)))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.origin = f'http://127.0.0.1:{cls.server.server_port}'
        cls.playwright = sync_playwright().start()
        options = {'headless': True}
        if os.environ.get('ATLAS_CHROMIUM_PATH'):
            options['executable_path'] = os.environ['ATLAS_CHROMIUM_PATH']
        cls.browser = cls.playwright.chromium.launch(**options)
        cls.artifacts = ROOT / 'test-artifacts'
        cls.artifacts.mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.context = self.browser.new_context(viewport={'width': 1440, 'height': 1000}, locale='en-US')
        # No third-party scripts or data requests are needed to import or view costs.
        self.context.route('**/*', lambda route: route.continue_() if urlparse(route.request.url).netloc == urlparse(self.origin).netloc else route.abort())
        self.page = self.context.new_page()
        self.js_errors = []
        self.page.on('pageerror', lambda error: self.js_errors.append(str(error)))
        self.page.goto(self.origin + '/import.html')

    def tearDown(self):
        self.context.close()
        self.assertEqual(self.js_errors, [], 'Browser JavaScript errors')

    def test_importer_storage_copy_and_synthetic_download(self):
        fixture = (ROOT / 'docs/demo/gcp-october.csv').read_bytes()
        rows = list(csv.DictReader(io.StringIO(fixture.decode('utf-8'))))
        self.assertEqual(sum(int(row['Cost']) for row in rows), 100)
        for path, report_name in (
            ('/import.html', 'current report'), ('/preview/import.html', 'current preview report'),
        ):
            with self.subTest(path=path):
                self.page.goto(self.origin + path)
                copy = self.page.locator('.privacy').filter(has_text='Your billing data stays here.')
                expect(copy).to_contain_text('CSV files are processed on this device and are not saved')
                expect(copy).to_contain_text(f'Open dashboard replaces only the {report_name} in this browser')
                expect(copy).to_contain_text('Save invoice month separately stores a Google Cloud summary')
                with self.page.expect_download() as download:
                    self.page.get_by_role('link', name='Download a synthetic Google Cloud billing CSV ($100)').click()
                self.assertEqual(download.value.suggested_filename, 'gcp-october.csv')
                self.assertEqual(download.value.path().read_bytes(), fixture)
                expect(self.page.locator('#step-2')).to_be_hidden()
                self.choose([{'name': download.value.suggested_filename, 'mimeType': 'text/csv', 'buffer': download.value.path().read_bytes()}])
                expect(self.page.locator('#format-0')).to_have_value('gcp')
                self.validate()
                expect(self.page.locator('#preview-metrics')).to_contain_text('$100.00')
                self.accept()
                expect(self.page.locator('#kpi-total')).to_have_text('$100.00')

    def choose(self, files):
        self.page.locator('#billing-files').set_input_files(files)
        self.page.locator('#read-files').click()
        expect(self.page.locator('#step-2')).to_be_visible()

    def validate(self):
        self.page.locator('#validate').click()
        expect(self.page.locator('#step-3')).to_be_visible()
        expect(self.page.locator('#status')).to_be_hidden()

    def accept(self):
        expect(self.page.locator('#open-report')).to_be_disabled()
        self.page.locator('#acknowledge').check()
        self.page.locator('#open-report').click()
        self.page.wait_for_url('**/dashboard.html?source=import')
        expect(self.page.locator('#mode-badge-header')).to_contain_text('REPORT DATA')

    def test_resources_explains_grouping_and_hides_share_when_displayed_net_is_zero(self):
        for credit, total_display, shares in (
            ('-99.996', '$0.00', ['N/A', 'N/A']),
            ('-100', '$0.00', ['N/A', 'N/A']),
            ('-50', '$50.00', ['200.0%', '-100.0%']),
        ):
            with self.subTest(credit=credit):
                self.page.goto(self.origin + '/import.html')
                aws = ('lineItem/UnblendedCost,lineItem/ResourceId,lineItem/UsageAccountId,product/regionCode,lineItem/ProductCode,lineItem/CurrencyCode\n'
                       '60,shared-name,123456789012,us-east-1,AmazonEC2,USD\n'
                       '40,shared-name,987654321098,us-west-2,AmazonEC2,USD\n'
                       f'{credit},other-resource,123456789012,us-east-1,AmazonEC2,USD\n')
                self.choose([{'name': 'resources.csv', 'mimeType': 'text/csv', 'buffer': aws.encode()}])
                self.validate()
                self.accept()
                expect(self.page.locator('#kpi-total')).to_have_text(total_display)
                self.page.locator('a[data-view="naming"]').click()
                copy = self.page.locator('#resource-description')
                expect(copy).to_contain_text('same mapped resource value may be combined')
                expect(copy).to_contain_text('Map a full resource ID')
                rows = self.page.locator('#table-naming-resources tbody tr')
                expect(rows).to_have_count(2)
                expect(rows.nth(0).locator('td')).to_have_text(['shared-name', '2', '$100.00', shares[0]])
                expect(rows.nth(1).locator('td')).to_have_text(['other-resource', '1', '-$50.00' if credit == '-50' else '-$100.00', shares[1]])
                self.page.locator('a[data-view="overview"]').click()
                self.page.locator('.report-actions summary').click()
                with self.page.expect_download() as download:
                    self.page.locator('#download-imported-report').click()
                report = json.loads(download.value.path().read_bytes())
                reported = {row['ResourceName']: row['BilledCost'] for row in report['resourceNames']}
                # Keep rounded report amounts and exact reconciliation data unchanged.
                self.assertEqual(reported, {'shared-name': 100, 'other-resource': round(float(credit), 2)})
                reconciliation = report['analysis']['reconciliation']
                self.assertAlmostEqual(reconciliation['sourceTotal'], 100 + float(credit), places=8)
                self.assertEqual(report['TotalBilledCost'], round(100 + float(credit), 2))
                self.assertEqual(reconciliation['exactDifference'], '-0.004' if credit == '-99.996' else '0')

    def open_adoption_fixture(self):
        aws = 'lineItem/UnblendedCost,lineItem/ResourceId,lineItem/UsageAccountId,product/regionCode,lineItem/ProductCode,lineItem/CurrencyCode\n10,i-0123456789abcdef0,123456789012,us-east-1,AmazonEC2,USD\n4,vol-0123456789abcdef0,123456789012,us-east-1,AmazonEC2,USD\n2,web-prod,123456789012,us-east-1,AmazonEC2,USD\n-1,,123456789012,us-east-1,AmazonEC2,USD\n'
        gcp = 'cost,service.description,resource.global_name,currency\n3,Compute Engine,//compute.googleapis.com/projects/atlas-prod/zones/us-central1-a/instances/web-prod,USD\n'
        self.choose([{'name': 'aws.csv', 'mimeType': 'text/csv', 'buffer': aws.encode()}, {'name': 'gcp.csv', 'mimeType': 'text/csv', 'buffer': gcp.encode()}])
        self.validate()
        self.accept()
        self.page.locator('.page-actions').get_by_role('link', name='Adopt into IaC').click()
        expect(self.page.locator('#workspace')).to_be_visible()
        expect(self.page.locator('#metrics')).to_contain_text('4 resources')

    def test_report_json_is_optional_for_adoption_and_csv_rebuilds_dashboard(self):
        aws = (b'lineItem/UnblendedCost,lineItem/ResourceId,lineItem/UsageAccountId,product/regionCode,lineItem/ProductCode,lineItem/CurrencyCode\n'
               b'10,i-0123456789abcdef0,123456789012,us-east-1,AmazonEC2,USD\n')
        files = [{'name': 'billing.csv', 'mimeType': 'text/csv', 'buffer': aws}]
        self.choose(files)
        self.validate()
        expect(self.page.locator('#report-json-note')).to_contain_text('import the original CSV files again')
        self.accept()
        self.page.locator('.report-actions summary').click()
        expect(self.page.locator('#report-json-note')).to_contain_text('at most 10 MiB')
        with self.page.expect_download() as download:
            self.page.locator('#download-imported-report').click()
        raw = download.value.path().read_bytes()

        # The same-origin current report opens without using the file picker.
        self.page.locator('.page-actions').get_by_role('link', name='Adopt into IaC').click()
        expect(self.page.locator('#metrics')).to_contain_text('1 resources')
        expect(self.page.locator('#report-json-note')).to_contain_text('without a JSON upload')

        # A fresh browser context can use compatible JSON only within the picker limit.
        with tempfile.TemporaryDirectory() as folder, self.browser.new_context() as fresh:
            fresh.route('**/*', lambda route: route.continue_() if urlparse(route.request.url).netloc == urlparse(self.origin).netloc else route.abort())
            page = fresh.new_page()
            page.goto(self.origin + '/adoption.html')
            expect(page.locator('#report-summary')).to_contain_text('Import your billing CSVs')
            expect(page.locator('#workspace')).to_be_hidden()
            cap = 10 * 1024 * 1024
            target = Path(folder) / 'report.json'
            target.write_bytes(raw.ljust(cap + 1, b' '))
            page.locator('#report-file').set_input_files(target)
            expect(page.locator('#error')).to_contain_text('at most 10 MiB')
            expect(page.locator('#workspace')).to_be_hidden()
            target.write_bytes(raw.ljust(cap, b' '))
            page.locator('#report-file').set_input_files(target)
            expect(page.locator('#metrics')).to_contain_text('1 resources')
            expect(page.locator('#error')).to_be_hidden()

        # Recovery starts without either the original local report or uploaded JSON.
        with self.browser.new_context(locale='en-US') as recovery:
            recovery.route('**/*', lambda route: route.continue_() if urlparse(route.request.url).netloc == urlparse(self.origin).netloc else route.abort())
            original_page = self.page
            self.page = recovery.new_page()
            try:
                self.page.goto(self.origin + '/import.html')
                self.choose(files)
                self.validate()
                self.accept()
                expect(self.page.locator('#kpi-total')).to_have_text('$10.00')
            finally:
                self.page = original_page

    def test_adoption_package_download_and_discovery_progress(self):
        self.open_adoption_fixture()
        expect(self.page.locator('#coverage-note')).to_contain_text('1 billing row(s)')
        self.page.locator('#select-ready').click()
        expect(self.page.locator('#selection-summary')).to_contain_text('3 selected')
        with self.page.expect_download() as info:
            self.page.locator('#download-package').click()
        with zipfile.ZipFile(info.value.path()) as package:
            self.assertIsNone(package.testzip())
            self.assertTrue(all(entry.date_time[:3] == (1980, 1, 1) for entry in package.infolist()))
            self.assertEqual(set(package.namelist()), {'candidates.json', 'adoption_tool.py', 'README.md'})
            self.assertEqual(package.read('adoption_tool.py'), (ROOT / 'adoption_tool.py').read_bytes())
            manifest = json.loads(package.read('candidates.json'))
        self.assertEqual(len(manifest['resources']), 3)
        self.assertEqual(manifest['resources'][0]['account'], '123456789012')
        self.page.screenshot(path=str(self.artifacts / 'adoption-desktop.png'), full_page=True)
        inventory = {'schemaVersion': 1, 'kind': 'atlas-adoption-inventory', 'resources': [{**manifest['resources'][0], 'status': 'imported', 'message': 'Clean plan <img src=x onerror=alert(1)>', 'checkedAt': '2026-10-23T00:00:00Z'}]}
        self.page.locator('#inventory-file').set_input_files({'name': 'inventory.json', 'mimeType': 'application/json', 'buffer': json.dumps(inventory).encode()})
        expect(self.page.locator('#inventory-summary')).to_contain_text('1 imported')
        expect(self.page.locator('#resource-rows')).to_contain_text('Clean plan <img')
        self.assertEqual(self.page.locator('#resource-rows img').count(), 0)
        expect(self.page.locator('#metrics')).to_contain_text('1 imported')
        self.page.locator('#select-ready').click()
        expect(self.page.locator('#selection-summary')).to_contain_text('2 selected')
        expect(self.page.locator('#resource-rows input').first).to_be_disabled()

    def test_adoption_scope_fill_invalid_results_and_mobile(self):
        report = {'sampleData': False, 'analysis': {'currency': 'USD'}, 'resourceInventory': [{'provider': 'aws', 'resourceId': 'i-0123456789abcdef0', 'cost': 10, 'sourceHashes': []}]}
        self.page.goto(self.origin + '/adoption.html')
        expect(self.page.locator('#status')).to_be_hidden()
        self.page.locator('#report-file').set_input_files({'name': 'report.json', 'mimeType': 'application/json', 'buffer': json.dumps(report).encode()})
        expect(self.page.locator('#metrics')).to_contain_text('0 ready')
        self.page.locator('#scope-options summary').click()
        self.page.locator('#aws-account').fill('123456789012')
        self.page.locator('#aws-region').fill('us-east-1')
        self.page.locator('#apply-scope').click()
        expect(self.page.locator('#metrics')).to_contain_text('1 ready')
        self.page.locator('#select-ready').click()
        expect(self.page.locator('#download-package')).to_be_enabled()
        self.page.locator('#inventory-file').set_input_files({'name': 'state.json', 'mimeType': 'application/json', 'buffer': b'{"version":4,"resources":[]}'})
        expect(self.page.locator('#error')).to_contain_text('Raw Terraform plan/state')
        expect(self.page.locator('#download-package')).to_be_enabled()
        self.page.set_viewport_size({'width': 390, 'height': 844})
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'))
        self.page.screenshot(path=str(self.artifacts / 'adoption-mobile.png'), full_page=True)
        self.page.locator('#report-file').set_input_files({'name': 'old.json', 'mimeType': 'application/json', 'buffer': b'{"resourceNames":[]}'})
        expect(self.page.locator('#error')).to_contain_text('lacks scoped resource inventory')
        expect(self.page.locator('#metrics')).to_contain_text('1 ready')

    def test_adoption_sample_report_cannot_download_real_import_package(self):
        report = {'sampleData': True, 'resourceInventory': [{'provider': 'aws', 'resourceId': 'i-0123456789abcdef0', 'account': '123456789012', 'region': 'us-east-1', 'cost': 10}]}
        self.page.goto(self.origin + '/adoption.html')
        expect(self.page.locator('#status')).to_be_hidden()
        self.page.locator('#report-file').set_input_files({'name': 'sample.json', 'mimeType': 'application/json', 'buffer': json.dumps(report).encode()})
        expect(self.page.locator('#report-summary')).to_contain_text('Sample report: preview only')
        self.page.locator('#select-ready').click()
        expect(self.page.locator('#download-package')).to_be_disabled()
        expect(self.page.locator('#resource-rows input')).to_be_disabled()

    def test_cur_parity_fixture_reaches_the_dashboard(self):
        self.choose([ROOT / 'tests' / 'fixtures' / 'cur' / 'synthetic.csv'])
        expect(self.page.locator('#format-0')).to_have_value('aws')
        self.validate()
        expect(self.page.locator('#preview-metrics')).to_contain_text('$100.00')
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$100.00')
        self.page.locator('.report-actions summary').click()
        with self.page.expect_download() as download:
            self.page.locator('#download-imported-report').click()
        report = json.loads(Path(download.value.path()).read_text())
        self.assertEqual(report['analysis']['currency'], 'USD')
        self.assertEqual(report['analysis']['billingPeriod']['start'], '2026-01-01T00:00:00.000Z')
        self.assertEqual(report['allocation']['unallocatedProductCost'], 30)
        self.assertEqual(next(p for p in report['products'] if p['Product'] == 'Payments')['BilledCost'], 70)

    def test_late_cur_tag_reallocates_spend_without_changing_dashboard_total(self):
        fixture = (ROOT / 'tests' / 'fixtures' / 'cur' / 'synthetic.csv').read_bytes()
        row = b',30,USD,AmazonEC2,Usage,\n'
        self.assertEqual(fixture.count(row), 1)
        revised = fixture.replace(row, b',30,USD,AmazonEC2,Usage,Data Platform\n')

        for prefix in ('', '/preview'):
            with self.subTest(prefix=prefix):
                for csv_bytes, unallocated, assigned in [(fixture, 30, 0), (revised, 0, 30)]:
                    self.page.goto(self.origin + prefix + '/import.html')
                    self.choose([{'name': 'synthetic.csv', 'mimeType': 'text/csv', 'buffer': csv_bytes}])
                    expect(self.page.locator('#format-0')).to_have_value('aws')
                    self.validate()
                    expect(self.page.locator('#preview-metrics')).to_contain_text('$100.00')
                    self.accept()
                    expect(self.page.locator('#kpi-total')).to_have_text('$100.00')
                    self.page.locator('.report-actions summary').click()
                    with self.page.expect_download() as download:
                        self.page.locator('#download-imported-report').click()
                    report = json.loads(Path(download.value.path()).read_text())
                    self.assertEqual(report['allocation']['unallocatedProductCost'], unallocated)
                    product_costs = {row['Product']: row['BilledCost'] for row in report['products']}
                    self.assertEqual(product_costs.get('Data Platform', 0), assigned)
                    self.assertEqual(product_costs['Payments'], 70)

    def test_gcp_upload_keeps_invoice_month_separate_from_usage_dates(self):
        self.choose([{'name': 'gcp-october.csv', 'mimeType': 'text/csv', 'buffer':
                      b'invoice.month,Cost,currency,service.description,usage_start_time,usage_end_time\n'
                      b'202610,30,USD,Cloud Storage,2026-09-29,2026-09-30\n'
                      b'202610,70,USD,Compute Engine,2026-10-01,2026-10-02\n'}])
        self.validate()
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$100.00')
        self.page.locator('.report-actions summary').click()
        with self.page.expect_download() as download:
            self.page.locator('#download-imported-report').click()
        analysis = json.loads(Path(download.value.path()).read_text())['analysis']
        self.assertEqual(analysis['invoiceMonth'], '202610')
        self.assertEqual(analysis['usagePeriod']['start'], '2026-09-29T00:00:00.000Z')

    def test_gcp_mixed_accounts_allow_report_but_not_invoice_history(self):
        header = 'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,billing_account_id'
        self.choose([{'name': 'multi-account.csv', 'mimeType': 'text/csv',
                      'buffer': (header + '\n202610,75,USD,Compute Engine,net_with_credits,fixture-a'
                                 + '\n202610,25,USD,Cloud Storage,net_with_credits,fixture-b').encode()}])
        self.validate()
        expect(self.page.locator('#validation-badge')).to_have_text('READY TO REVIEW')
        expect(self.page.locator('#invoice-save-help')).to_contain_text('Separate Google Cloud billing accounts')
        expect(self.page.locator('#save-invoice-button')).to_be_disabled()
        self.page.locator('#acknowledge').check()
        expect(self.page.locator('#open-report')).to_be_enabled()
        expect(self.page.locator('#save-invoice-button')).to_be_disabled()

    def test_invoice_history_refuses_unknown_currency_but_preserves_legacy_rows_and_reports(self):
        header = 'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis'
        invalid = ('ZZZ', 'XXX', 'XTS')
        legacy = [
            {'id': f'{code}-{month}', 'series': f'Legacy {code}', 'month': month, 'currency': code,
             'basis': 'billed', 'credits': 'net_with_credits', 'total': amount}
            for code in invalid
            for month, amount in [('202610', '100.1234'), ('202611', '105.2234')]
        ]
        for prefix, db_name in (('', 'cloud-cost-atlas'), ('/preview', 'cloud-cost-atlas-design-preview')):
            with self.subTest(prefix=prefix):
                path = self.origin + prefix + '/import.html'
                self.page.goto(path)
                self.page.evaluate('''([name, rows]) => new Promise((resolve, reject) => {
                    const request = indexedDB.open(name, 1);
                    request.onupgradeneeded = () => request.result.createObjectStore('reports');
                    request.onerror = () => reject(request.error);
                    request.onsuccess = () => {
                        const db = request.result;
                        const tx = db.transaction('reports', 'readwrite');
                        tx.objectStore('reports').put(rows, 'gcp-invoice-history');
                        tx.oncomplete = () => { db.close(); resolve(); };
                        tx.onerror = () => { db.close(); reject(tx.error); };
                    };
                })''', [db_name, legacy])
                self.page.reload()
                rows = self.page.locator('#invoice-rows tr')
                expect(rows).to_have_count(6)
                for code in invalid:
                    pair = rows.filter(has_text=f'Legacy {code}')
                    expect(pair).to_have_count(2)
                    expect(pair.first).to_contain_text('105.22')
                    self.page.locator('#invoice-earlier').select_option(f'{code}-202610')
                    self.page.locator('#invoice-later').select_option(f'{code}-202611')
                    expect(self.page.locator('#invoice-delta')).to_contain_text('currency that Atlas cannot compare')
                    expect(self.page.locator('#download-invoice-comparison')).to_be_disabled()

                def upload(month, amount, currency):
                    self.page.goto(path)
                    self.choose([{'name': 'invoice.csv', 'mimeType': 'text/csv', 'buffer':
                                 (header + f'\n{month},{amount},{currency},Compute Engine,net_with_credits\n').encode()}])
                    self.validate()
                    self.page.locator('#acknowledge').check()

                for code in invalid:
                    upload('202612', '103.1234', code)
                    expect(self.page.locator('#invoice-save-help')).to_contain_text(f'History cannot save {code}')
                    expect(self.page.locator('#save-invoice-button')).to_be_disabled()
                    expect(self.page.locator('#open-report')).to_be_enabled()
                with self.page.expect_download() as download:
                    self.page.locator('#download-report').click()
                report = json.loads(Path(download.value.path()).read_text())
                self.assertEqual(report['analysis']['currency'], 'XTS')
                self.assertEqual(report['analysis']['invoiceTotal'], '103.12')

                upload('202610', '100.12', 'USD')
                self.page.locator('#invoice-series').fill('Legacy ZZZ')
                self.page.locator('#save-invoice-button').click()
                expect(self.page.locator('#invoice-save-status')).to_contain_text('different currency')
                self.assertEqual(self.page.evaluate('ReportStore.getHistory()'), legacy)
                self.page.once('dialog', lambda dialog: dialog.accept())
                self.page.get_by_role('button', name='Remove 2026-10 for Legacy ZZZ', exact=True).click()
                expect(rows).to_have_count(5)
                expected_legacy = [r for r in legacy if r['id'] != 'ZZZ-202610']
                self.assertEqual(self.page.evaluate('ReportStore.getHistory()'), expected_legacy)
                self.page.locator('#save-invoice-button').click()
                expect(self.page.locator('#invoice-save-status')).to_contain_text('Invoice month saved')

                upload('202611', '125.12', 'USD')
                self.page.locator('#invoice-series').fill('Legacy ZZZ')
                self.page.locator('#save-invoice-button').click()
                expect(self.page.locator('#invoice-save-status')).to_contain_text('different currency')
                # The overlapping ZZZ November row is still intact; use a later month for the USD control.
                upload('202612', '125.12', 'USD')
                self.page.locator('#invoice-series').fill('Legacy ZZZ')
                self.page.locator('#save-invoice-button').click()
                expect(self.page.locator('#invoice-save-status')).to_contain_text('Invoice month saved')
                expect(self.page.locator('#invoice-delta')).to_contain_text('+$25.00')
                expect(self.page.locator('#download-invoice-comparison')).to_be_enabled()

                for month, amount in [('202610', '100.1234'), ('202611', '105.2234')]:
                    upload(month, amount, 'BGN')
                    self.page.locator('#invoice-series').fill('Historical')
                    self.page.locator('#save-invoice-button').click()
                    expect(self.page.locator('#invoice-save-status')).to_contain_text('Invoice month saved')
                expect(rows).to_have_count(9)
                ids = {(row['series'], row['month']): row['id'] for row in self.page.evaluate('ReportStore.getHistory()')}
                self.page.locator('#invoice-earlier').select_option(ids[('Historical', '202610')])
                self.page.locator('#invoice-later').select_option(ids[('Historical', '202611')])
                expect(self.page.locator('#invoice-delta')).to_contain_text('+BGN')
                with self.page.expect_download() as comparison:
                    self.page.locator('#download-invoice-comparison').click()
                data = list(csv.DictReader(io.StringIO(Path(comparison.value.path()).read_text())))
                self.assertEqual([(r['currency'], r['earlier_total'], r['later_total'], r['change']) for r in data],
                                 [('BGN', '100.12', '105.22', '5.10')])
                upload('202612', '125.00', 'EUR')
                self.page.locator('#invoice-series').fill('Historical')
                self.page.locator('#save-invoice-button').click()
                expect(self.page.locator('#invoice-save-status')).to_contain_text('Invoice month saved')
                stored = self.page.evaluate('ReportStore.getHistory()')
                ids = {(row['series'], row['month']): row['id'] for row in stored}
                self.page.locator('#invoice-earlier').select_option(ids[('Historical', '202611')])
                self.page.locator('#invoice-later').select_option(ids[('Historical', '202612')])
                expect(self.page.locator('#invoice-delta')).to_contain_text('The currencies differ')
                expect(self.page.locator('#download-invoice-comparison')).to_be_disabled()
                self.assertEqual([item for item in stored if item['id'] in {r['id'] for r in legacy}], expected_legacy)

    def test_gcp_multipart_history_blocks_declared_overlap_and_accepts_parts(self):
        header = 'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis'
        def csv_file(name, amount, service='Compute Engine'):
            return {'name': name + '.csv', 'mimeType': 'text/csv',
                    'buffer': (header + f'\n202610,{amount},USD,{service},net_with_credits').encode()}

        def preview(files, scope='Fixture'):
            self.page.goto(self.origin + '/import.html')
            self.choose(files)
            self.validate()
            self.page.locator('#invoice-series').fill(scope)
            self.page.locator('#acknowledge').check()
            expect(self.page.locator('#open-report')).to_be_enabled()

        save = self.page.locator('#save-invoice-button')
        relationship = self.page.locator('#invoice-parts')
        rows = self.page.locator('#invoice-rows')
        status = self.page.locator('#invoice-save-status')

        preview([csv_file('complete', 105)])
        save.click()
        expect(status).to_contain_text('Invoice month saved')
        expect(rows).to_contain_text('$105.00')

        preview([csv_file('complete', 105), csv_file('alternate', 105, 'Cloud Storage')])
        expect(self.page.locator('#preview-metrics')).to_contain_text('$210.00')
        expect(relationship).to_have_value('')
        expect(save).to_be_disabled()
        relationship.select_option('overlapping_views')
        expect(self.page.locator('#invoice-parts-help')).to_contain_text('Import just one complete view')
        expect(save).to_be_disabled()
        expect(self.page.locator('#download-report')).to_be_enabled()
        expect(rows.locator('tr')).to_have_count(1)
        expect(rows).to_contain_text('$105.00')
        self.page.reload()
        expect(rows.locator('tr')).to_have_count(1)
        expect(rows).to_contain_text('$105.00')

        preview([csv_file('part-1', 100), csv_file('part-2', 5, 'Cloud Storage')], 'Parts fixture')
        relationship.select_option('disjoint_parts')
        expect(save).to_be_enabled()
        self.page.locator('#back-mappings').click()
        self.validate()
        self.page.locator('#acknowledge').check()
        expect(relationship).to_have_value('')
        expect(save).to_be_disabled()
        relationship.select_option('disjoint_parts')
        save.click()
        expect(status).to_contain_text('Invoice month saved')
        expect(rows.locator('tr')).to_have_count(2)
        expect(rows.locator('tr').filter(has_text='Parts fixture')).to_contain_text('$105.00')

        preview([csv_file('corrected', 111)])
        self.page.once('dialog', lambda dialog: dialog.dismiss())
        save.click()
        expect(status).to_contain_text('Replacement cancelled')
        expect(rows).not_to_contain_text('$111.00')
        self.page.once('dialog', lambda dialog: dialog.accept())
        save.click()
        expect(status).to_contain_text('Invoice month replaced')
        expect(rows.locator('tr')).to_have_count(2)
        expect(rows).to_contain_text('$111.00')
        expect(rows.locator('tr').filter(has_text='Parts fixture')).to_contain_text('$105.00')

    def test_gcp_invoice_history_retains_separate_months_and_requires_correction_confirmation(self):
        def upload(month, total, marker='net_with_credits', example=None, scope='Main account'):
            self.page.goto(self.origin + '/import.html')
            if example:
                files = [str(ROOT / 'docs' / 'demo' / example)]
            else:
                files = [{'name': 'invoice.csv', 'mimeType': 'text/csv', 'buffer':
                          ("invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,usage_start_time,usage_end_time\n"
                           f"{month},{total},USD,Compute Engine,{marker},2026-09-29,2026-09-30\n").encode()}]
            self.choose(files)
            self.validate()
            self.page.locator('#invoice-series').fill(scope)
            expect(self.page.locator('#save-invoice-button')).to_be_disabled()
            self.page.locator('#acknowledge').check()

        def save(expected):
            self.page.locator('#save-invoice-button').click()
            expect(self.page.locator('#invoice-save-status')).to_contain_text(expected)

        upload('202610', 100, example='gcp-october.csv')
        save('Invoice month saved')
        save('already saved')
        upload('202611', 130, example='gcp-november.csv')
        save('Invoice month saved')
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$30.00')
        self.page.reload()
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$30.00')
        expect(self.page.locator('#invoice-rows tr')).to_have_count(2)
        upload('202610', 105, example='gcp-october-corrected.csv')
        self.page.once('dialog', lambda dialog: dialog.dismiss())
        save('Replacement cancelled')
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$30.00')
        self.page.once('dialog', lambda dialog: dialog.accept())
        save('Invoice month replaced')
        expect(self.page.locator('#invoice-rows tr')).to_have_count(2)
        self.page.reload()
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$25.00')
        expect(self.page.locator('#invoice-rows')).to_contain_text('$105.00')
        expect(self.page.locator('#invoice-rows')).to_contain_text('$130.00')
        self.assertIsNone(self.page.evaluate('ReportStore.get()'))
        with self.page.expect_download() as comparison:
            self.page.locator('#download-invoice-comparison').click()
        downloaded = list(csv.reader(io.StringIO(Path(comparison.value.path()).read_text())))
        self.assertEqual(downloaded[1][:2], ['202610', '202611'])
        self.assertEqual(downloaded[1][5:8], ['105', '130', '25'])

        upload('202610', 130, 'before_credits')
        save('different currency, cost basis, or credit treatment')
        expect(self.page.locator('#invoice-rows')).to_contain_text('$105.00')
        upload('202612', 130, 'before_credits')
        save('Invoice month saved')
        upload('202701', 180, scope='Other account')
        save('Invoice month saved')
        self.page.reload()
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$25.00')
        earlier = self.page.locator('#invoice-earlier')
        later = self.page.locator('#invoice-later')
        later.select_option(label='2026-12 · Main account · USD · Before credits')
        expect(self.page.locator('#invoice-delta')).to_contain_text('One month includes credits and the other does not')
        self.page.once('dialog', lambda dialog: dialog.accept())
        self.page.get_by_role('button', name='Remove 2027-01 for Other account').click()
        expect(later.locator('option:checked')).to_have_text('2026-12 · Main account · USD · Before credits')
        expect(earlier.locator('option:checked')).to_have_text('2026-10 · Main account · USD · After credits')
        expect(self.page.locator('#invoice-delta')).to_contain_text('One month includes credits and the other does not')
        self.page.once('dialog', lambda dialog: dialog.accept())
        self.page.get_by_role('button', name='Remove 2026-12 for Main account').click()
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$25.00')
        expect(self.page.locator('#invoice-rows tr')).to_have_count(2)
        self.page.goto(self.origin + '/preview/import.html')
        expect(self.page.locator('#invoice-history-status')).to_have_text('No invoice months saved in this browser yet.')

    def test_dashboard_clear_cannot_delete_newer_report_and_history_is_independent(self):
        october = ROOT / 'docs' / 'demo' / 'gcp-october-corrected.csv'
        november = ROOT / 'docs' / 'demo' / 'gcp-november.csv'
        current = self.context.new_page()
        current.on('pageerror', lambda error: self.js_errors.append(str(error)))

        def open_report(page, fixture, total, *, save=False):
            page.goto(self.origin + '/import.html')
            page.locator('#billing-files').set_input_files(str(fixture))
            page.locator('#read-files').click()
            expect(page.locator('#step-2')).to_be_visible()
            page.locator('#validate').click()
            expect(page.locator('#step-3')).to_be_visible()
            page.locator('#acknowledge').check()
            if save:
                page.locator('#invoice-series').fill('Clear isolation')
                page.locator('#save-invoice-button').click()
                expect(page.locator('#invoice-save-status')).to_contain_text('Invoice month saved')
            page.locator('#open-report').click()
            page.wait_for_url('**/dashboard.html?source=import')
            expect(page.locator('#kpi-total')).to_have_text(total)

        def click_clear(page):
            page.locator('.report-actions summary').click()
            page.locator('#clear-imported-report').click()

        def stale_clear(page):
            click_clear(page)
            expect(page.locator('#import-status')).to_contain_text('Nothing was deleted.')
            expect(page.locator('#clear-imported-report')).to_be_disabled()

        open_report(self.page, october, '$105.00', save=True)
        legacy_report = self.page.evaluate('ReportStore.get()')
        self.page.evaluate("""() => new Promise((resolve, reject) => {
            const request = indexedDB.open('cloud-cost-atlas', 1);
            request.onerror = () => reject(request.error);
            request.onsuccess = () => {
                const db = request.result;
                const transaction = db.transaction('reports', 'readwrite');
                transaction.oncomplete = () => { db.close(); resolve(); };
                transaction.onabort = () => { db.close(); reject(transaction.error); };
                transaction.objectStore('reports').delete('current-acceptance');
            };
        })""")
        self.page.reload()
        expect(self.page.locator('#kpi-total')).to_have_text('$105.00')
        self.assertEqual(self.page.evaluate('ReportStore.get()'), legacy_report)
        open_report(current, november, '$130.00', save=True)

        stale_clear(self.page)
        current.reload()
        expect(current.locator('#kpi-total')).to_have_text('$130.00')

        open_report(self.page, october, '$105.00')
        open_report(current, october, '$105.00')
        stale_clear(self.page)  # Identical contents do not make a newer acceptance the same record.
        current.reload()
        expect(current.locator('#kpi-total')).to_have_text('$105.00')

        click_clear(current)
        current.wait_for_url('**/import.html')
        current.reload()
        expect(current.locator('#invoice-rows tr')).to_have_count(2)
        expect(current.locator('#invoice-rows')).to_contain_text('$105.00')
        expect(current.locator('#invoice-rows')).to_contain_text('$130.00')
        self.assertIsNone(current.evaluate('ReportStore.get()'))

        open_report(current, november, '$130.00')
        self.page.goto(self.origin + '/import.html')
        self.page.once('dialog', lambda dialog: dialog.accept())
        self.page.get_by_role('button', name='Remove 2026-10 for Clear isolation').click()
        expect(self.page.locator('#invoice-rows tr')).to_have_count(1)
        self.page.reload()
        expect(self.page.locator('#invoice-rows tr')).to_have_count(1)
        expect(self.page.locator('#invoice-rows')).to_contain_text('$130.00')
        expect(self.page.locator('#invoice-rows')).not_to_contain_text('$105.00')
        current.reload()
        expect(current.locator('#kpi-total')).to_have_text('$130.00')

    def test_gcp_history_blocks_known_cross_account_comparison_and_replacement(self):
        account_a, account_b = '012345-6789AB-CDEF01', '987654-3210FE-DCBA98'

        def save(month, cost, account, expected, *, confirm=False):
            self.page.goto(self.origin + '/import.html')
            body = (f'invoice.month,Cost,currency,service.description,AtlasGcpCostBasis,billing_account_id\n'
                    f'{month},{cost},USD,Compute Engine,net_with_credits,{account}\n')
            self.choose([{'name': 'month.csv', 'mimeType': 'text/csv', 'buffer': body.encode()}])
            self.validate()
            self.page.locator('#invoice-series').fill('Atlas scope')
            self.page.locator('#acknowledge').check()
            if confirm:
                self.page.once('dialog', lambda dialog: dialog.accept())
            self.page.locator('#save-invoice-button').click()
            expect(self.page.locator('#invoice-save-status')).to_contain_text(expected)

        save('202610', 100, account_a, 'Invoice month saved')
        save('202611', 130, account_b, 'different billing account')
        save('202610', 105, account_b, 'different billing account')
        save('202610', 105, '', 'correction has no complete account ID')
        expect(self.page.locator('#invoice-rows tr')).to_have_count(1)
        expect(self.page.locator('#download-invoice-comparison')).to_be_disabled()
        expect(self.page.locator('#invoice-rows')).to_contain_text('$100.00')

        save('202611', 130, account_a.lower(), 'Invoice month saved')
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$30.00')
        expect(self.page.locator('#invoice-delta')).to_contain_text('CSV account IDs match')
        save('202610', 105, account_a, 'Invoice month replaced', confirm=True)
        self.page.reload()
        expect(self.page.locator('#invoice-delta')).to_contain_text('+$25.00')
        history = self.page.evaluate('ReportStore.getHistory()')
        self.assertRegex(history[0]['accountMarker'], r'^[0-9a-f]{64}$')
        self.assertEqual(history[0]['accountMarker'], history[1]['accountMarker'])
        self.assertNotIn(account_a, json.dumps(history))
        self.assertNotIn(account_b, json.dumps(history))

        def download_comparison():
            with self.page.expect_download() as info:
                self.page.locator('#download-invoice-comparison').click()
            self.assertEqual(info.value.suggested_filename, 'atlas-invoice-comparison.csv')
            return Path(info.value.path()).read_text()

        summary = download_comparison()
        self.assertNotIn('Atlas scope', summary)
        self.assertNotIn(account_a, summary)
        self.assertNotIn(history[0]['accountMarker'], summary)
        self.assertEqual(list(csv.DictReader(io.StringIO(summary))), [{
            'earlier_invoice_month': '202610', 'later_invoice_month': '202611', 'currency': 'USD',
            'cost_basis': 'billed', 'credit_treatment': 'net_with_credits', 'earlier_total': '105',
            'later_total': '130', 'change': '25', 'account_scope_evidence': 'account_ids_match',
        }])

        save('202612', 140, 'REDACTED', 'Invoice month saved')
        expect(self.page.locator('#invoice-delta')).to_contain_text('Comparison relies on your declared scope')
        self.assertTrue(download_comparison().strip().endswith(',declared_scope'))
        self.page.locator('#invoice-later').select_option(label='2026-11 · Atlas scope · USD · After credits')
        expect(self.page.locator('#download-invoice-comparison')).to_be_disabled()
        expect(self.page.locator('#invoice-delta')).to_contain_text('same invoice month')
        self.page.locator('#invoice-later').select_option(label='2026-10 · Atlas scope · USD · After credits')
        expect(self.page.locator('#invoice-delta')).to_contain_text('Swap the two selections')
        expect(self.page.locator('#download-invoice-comparison')).to_be_disabled()
        with self.page.expect_download() as info:
            self.page.locator('#download-report').click()
        raw = Path(info.value.path()).read_text()
        self.assertNotIn('accountMarker', raw)
        self.assertNotIn(account_a, raw)

    def test_focus_overlap_warning_survives_export_and_report_reload(self):
        identity = 'BillingCurrency,InvoiceIssuerName,BillingAccountId,InvoiceId,InvoiceDetailId,'
        invoice = identity + 'InvoiceDetailGrain,InvoiceIssueStatus,BilledCost\n'
        invoice += 'USD,Demo Issuer,Demo Account,I-1,D-1,"{""ServiceName"":""Compute""}",Issued,105\n'
        usage = identity + 'BilledCost\nUSD,Demo Issuer,Demo Account,I-1,D-1,100\n'
        self.choose([
            {'name': 'invoice.csv', 'mimeType': 'text/csv', 'buffer': invoice.encode()},
            {'name': 'usage.csv', 'mimeType': 'text/csv', 'buffer': usage.encode()},
        ])
        self.validate()
        warning = 'same invoice detail'
        expect(self.page.locator('#warning-list')).to_contain_text(warning)
        expect(self.page.locator('#download-report')).to_be_disabled()
        expect(self.page.locator('#open-report')).to_be_disabled()
        self.page.locator('#acknowledge').check()
        with self.page.expect_download() as info:
            self.page.locator('#download-report').click()
        report = json.loads(Path(info.value.path()).read_text())
        self.assertEqual(report['TotalBilledCost'], 205)
        self.assertTrue(any(warning in note for note in report['analysis']['warnings']))
        self.page.locator('#open-report').click()
        self.page.wait_for_url('**/dashboard.html?source=import')
        for _ in range(2):
            self.page.locator('.quality-panel summary').click()
            expect(self.page.locator('#report-warnings')).to_contain_text(warning)
            self.page.reload()

    def test_preview_explains_rounded_cost_without_negative_zero(self):
        for currency, raw, delta in [
            ('KWD', '1.2344', '−0.0004 KWD'),
            ('JPY', '10.49', '−0.49 JPY'),
            ('USD', '1.2344', '−0.0044 USD'),
            ('USD', '1.2300', 'none'),
            ('USD', '1.2299999999', 'less than 0.00000001 USD (report is higher)'),
        ]:
            self.page.goto(self.origin + '/import.html')
            self.choose([{'name': 'focus.csv', 'mimeType': 'text/csv', 'buffer':
                          f'BilledCost,BillingCurrency,Product\n{raw},{currency},Payments\n'.encode()}])
            self.validate()
            evidence = self.page.locator('#reconciliation')
            expect(evidence).to_contain_text(f'Rounding difference: {delta}.')
            expect(evidence).to_contain_text('not completeness against your cloud invoice')

    def test_saved_report_keeps_rounding_evidence_after_reload(self):
        self.choose([{'name': 'focus.csv', 'mimeType': 'text/csv', 'buffer':
                      b'BilledCost,BillingCurrency,Product\n1.2344,KWD,Payments\n'}])
        self.validate()
        expect(self.page.locator('#reconciliation')).to_contain_text('Rounding difference: −0.0004 KWD.')
        self.accept()
        for _ in range(2):
            self.page.locator('.quality-panel summary').click()
            expect(self.page.locator('#report-quality')).to_contain_text('Rounding difference: −0.0004 KWD.')
            self.page.reload()
        self.page.evaluate('''async () => {
            const report = await ReportStore.get();
            delete report.analysis.reconciliation.exactDifference;
            await ReportStore.save(report);
        }''')
        self.page.reload()
        self.page.locator('.quality-panel summary').click()
        expect(self.page.locator('#report-quality')).to_contain_text('Rounding difference: −0.0004 KWD.')

    def test_currency_specific_precision_reaches_the_dashboard(self):
        for currency, raw, total, display in [
            ('KWD', '1.2344', 1.234, '1.234'),
            ('JPY', '10.49', 10, '10'),
        ]:
            self.choose([{'name': 'focus.csv', 'mimeType': 'text/csv', 'buffer':
                          f'BilledCost,BillingCurrency,Product\n{raw},{currency},Payments\n'.encode()}])
            self.validate()
            expect(self.page.locator('#preview-metrics')).to_contain_text(display)
            self.accept()
            expected = self.page.evaluate(
                '([currency, total]) => new Intl.NumberFormat("en-US", {style: "currency", currency}).format(total)',
                [currency, total])
            expect(self.page.locator('#kpi-total')).to_have_text(expected)
            menu = self.page.locator('.report-actions')
            if menu.get_attribute('open') is None:
                menu.locator('summary').click()
            with self.page.expect_download() as download:
                self.page.locator('#download-imported-report').click()
            report = json.loads(Path(download.value.path()).read_text())
            self.assertEqual(report['TotalBilledCost'], total)
            self.assertEqual(report['products'][0]['BilledCost'], total)
            self.page.goto(self.origin + '/import.html')

    def test_demo_correction_replaces_the_original_import(self):
        for file, total, unallocated in [
            (ROOT / 'tests' / 'fixtures' / 'cur' / 'synthetic.csv', 100, 30),
            (ROOT / 'docs' / 'demo' / 'aws-corrected.csv', 105, 35),
        ]:
            self.choose([file])
            expect(self.page.locator('#format-0')).to_have_value('aws')
            self.validate()
            expect(self.page.locator('#preview-metrics')).to_contain_text(f'${total}.00')
            self.accept()
            expect(self.page.locator('#kpi-total')).to_have_text(f'${total}.00')
            self.page.locator('.report-actions summary').click()
            with self.page.expect_download() as download:
                self.page.locator('#download-imported-report').click()
            report = json.loads(Path(download.value.path()).read_text())
            self.assertEqual(report['allocation']['unallocatedProductCost'], unallocated)
            self.assertEqual(next(p for p in report['products'] if p['Product'] == 'Payments')['BilledCost'], 70)
            if total == 100:
                menu = self.page.locator('.report-actions')
                if menu.get_attribute('open') is None:
                    menu.locator('summary').click()
                self.page.get_by_role('link', name='Import a new report').click()
                self.page.wait_for_url('**/import.html')
        self.page.reload()
        expect(self.page.locator('#kpi-total')).to_have_text('$105.00')

    def test_focus_nullable_and_conflicting_ownership_tags(self):
        rows = 'BilledCost,BillingCurrency,ProviderName,Tags\n'
        rows += '20,USD,AWS,"{""Product"":""Payments"",""Platform"":null}"\n'
        rows += '10,USD,AWS,"{""Product"":""First"",""product"":""Second""}"\n'
        self.choose([{'name': 'focus.csv', 'mimeType': 'text/csv', 'buffer': rows.encode()}])
        expect(self.page.locator('#format-0')).to_have_value('focus')
        self.validate()
        warnings = self.page.locator('#warning-list')
        expect(warnings).to_contain_text('ownership tags have conflicting values')
        expect(warnings).not_to_contain_text('tags could not be parsed')
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$30.00')
        self.page.locator('.report-actions summary').click()
        with self.page.expect_download() as download:
            self.page.locator('#download-imported-report').click()
        report = json.loads(Path(download.value.path()).read_text())
        self.assertEqual(report['allocation']['unallocatedProductCost'], 10)
        self.assertEqual(next(p for p in report['products'] if p['Product'] == 'Payments')['BilledCost'], 20)

    def test_connected_view_contract_keeps_private_and_uploaded_reports_separate(self):
        self.choose([ROOT / 'tests' / 'fixtures' / 'cur' / 'synthetic.csv'])
        self.validate()
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$100.00')

        # The future private route is simulated here. No account, endpoint or
        # login is exposed by the public dashboard; storage is real IndexedDB.
        path = self.origin + '/__atlas_fixture_connected.html'
        html = """<!doctype html><html lang="en"><meta charset="utf-8">
            <script src="/report_store.js"></script>
            <script src="/report_view_session.js"></script>
            <output id="state">hidden</output>
            <script>
            const pending = [];
            let uploadReads = 0;
            const view = createReportViewSession({
                readConnected: tenant => new Promise(resolve => pending.push({tenant, resolve})),
                readUpload: () => { uploadReads++; return ReportStore.get(); },
                render: ({status, source, report}) => {
                    document.querySelector('#state').textContent = report
                        ? source + ':' + report.TotalBilledCost : status;
                },
            });
            addEventListener('pagehide', view.clear);
            addEventListener('pageshow', event => { if (event.persisted) view.clear(); });
            </script></html>"""
        self.page.route(path, lambda route: route.fulfill(content_type='text/html', body=html))
        self.page.goto(path)
        state = self.page.locator('#state')
        expect(state).to_have_text('hidden')
        self.page.evaluate("() => { void view.openConnected('a'); pending[0].resolve({TotalBilledCost:105}); }")
        expect(state).to_have_text('connected:105')
        self.assertEqual(self.page.evaluate('uploadReads'), 0)

        self.page.evaluate("""() => {
            void view.openConnected('a');
            void view.openConnected('b');
            pending[2].resolve({TotalBilledCost:50});
            pending[1].resolve({TotalBilledCost:105});
        }""")
        expect(state).to_have_text('connected:50')
        self.page.evaluate("""() => {
            void view.openConnected('b');
            view.clear();
            pending[3].resolve({TotalBilledCost:50});
        }""")
        expect(state).to_have_text('hidden')

        self.page.evaluate("""() => {
            void view.openConnected('a');
            dispatchEvent(new PageTransitionEvent('pagehide', {persisted:true}));
            dispatchEvent(new PageTransitionEvent('pageshow', {persisted:true}));
            pending[4].resolve({TotalBilledCost:105});
        }""")
        expect(state).to_have_text('hidden')
        self.page.goto(self.origin + '/import.html')
        self.page.go_back()
        expect(state).to_have_text('hidden')
        self.page.evaluate('view.openUpload()')
        expect(state).to_have_text('upload:100')
        self.page.goto(self.origin + '/dashboard.html?source=import')
        expect(self.page.locator('#kpi-total')).to_have_text('$100.00')

    def start_node_fixture(self, fixture):
        proc = subprocess.Popen(
            ['node', str(ROOT / 'tests/fixtures' / fixture)],
            stdout=subprocess.PIPE, text=True,
        )

        def stop_fixture():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            proc.stdout.close()

        self.addCleanup(stop_fixture)
        ready = Queue()
        threading.Thread(target=lambda: ready.put(proc.stdout.readline()), daemon=True).start()
        try:
            port = int(ready.get(timeout=10))
        except (Empty, ValueError):
            self.fail(f'Private HTTP fixture could not start; process exit: {proc.poll()}')
        return f'http://127.0.0.1:{port}'

    def test_connected_report_uses_the_private_http_handler_and_preserves_the_upload(self):
        faulthandler.dump_traceback_later(45)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        origin = self.start_node_fixture('private_billing_browser.cjs')
        # No request interception on this independent loopback-only page. Log
        # unexpected origins without holding network traffic during assertions.
        context = self.browser.new_context(locale='en-US')
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(10_000)
        errors, external = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: external.append(request.url) if
                urlparse(request.url).netloc != urlparse(origin).netloc else None)
        print('private browser fixture ready', flush=True)
        page.goto(origin + '/import.html')
        page.locator('#billing-files').set_input_files(ROOT / 'tests/fixtures/cur/synthetic.csv')
        page.locator('#read-files').click()
        expect(page.locator('#step-2')).to_be_visible()
        page.locator('#validate').click()
        expect(page.locator('#step-3')).to_be_visible()
        page.locator('#acknowledge').check()
        page.locator('#open-report').click()
        expect(page.locator('#kpi-total')).to_have_text('$100.00')
        print('private browser original upload verified', flush=True)

        page.goto(origin + '/__fixture/private-browser')
        state = page.locator('#fixture-output')
        headers = page.locator('#fixture-response')
        connected = page.get_by_role('button', name='Open connected report')

        def open_connected(token, status, view_state, evidence):
            print(f'private browser setting fixture session for HTTP {status}', flush=True)
            context.add_cookies([{
                'name': 'atlas-fixture-session', 'value': token, 'url': origin, 'httpOnly': True,
            }])
            connected.click()
            expect(headers).to_have_text(f'{status}|private, no-store|{evidence}')
            expect(state).to_have_text(view_state)

        open_connected('fx-965ed1', 200, 'connected:105', '2026-02-02T02:00:00.000Z|35')
        open_connected('fx-ab64d3', 404, 'unavailable', 'no report')
        open_connected('fx-1186c0', 401, 'unavailable', 'no report')
        page.get_by_role('button', name='Open local report').click()
        expect(state).to_have_text('upload:100')
        page.goto(origin + '/dashboard.html?source=import')
        expect(page.locator('#kpi-total')).to_have_text('$100.00')
        self.assertEqual(errors, [])
        self.assertEqual(external, [])
        print('private browser response and preserved upload verified', flush=True)

    def test_private_refresh_and_disconnect_keep_the_accepted_browser_report(self):
        origin = self.start_node_fixture('private_billing_actions_browser.cjs')
        context = self.browser.new_context(locale='en-US')
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(10_000)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def login(value='fx-operator'):
            context.add_cookies([{
                'name': 'atlas-action-session', 'value': value, 'url': origin, 'httpOnly': True,
            }])

        def control(command):
            request = Request(origin + '/__control?command=' + command, method='POST',
                              headers={'X-Atlas-Fixture-Control': 'yes'})
            with urlopen(request, timeout=8) as response:
                return json.load(response)

        def click(id):
            page.locator('#' + id).click()

        def expect_view(status, accepted=''):
            expect(page.locator('#status')).to_have_text(status)
            expect(page.locator('#accepted')).to_have_text(accepted)

        t1 = '100 | 2026-02-02T01:00:00.000Z'
        t2 = '105 | 2026-02-02T02:00:00.000Z'
        login()
        page.goto(origin)
        click('load')
        expect_view('idle', t1)

        click('refresh')
        expect_view('retry-submit', t1)
        first = control('state')['queued']
        self.assertTrue(first)
        click('refresh')
        expect_view('queued', t1)
        self.assertEqual(control('state')['queued'], first)
        self.assertEqual(control('state')['submits'], 2)
        control('start')
        click('check')
        expect_view('running', t1)
        self.assertEqual(control('finish')['status'], 'completed')
        click('check')
        expect_view('completed', t2)

        control('viewer')
        click('refresh')
        expect_view('read-only', t2)
        expect(page.locator('#refresh')).to_be_disabled()
        expect(page.locator('#disconnect')).to_be_disabled()
        control('manager')
        click('load')
        expect_view('idle', t2)
        control('advance-generation')
        click('disconnect')
        expect_view('selection-reloaded', t2)
        self.assertEqual(control('state')['disconnects'], 1)

        click('refresh')
        expect_view('queued', t2)
        control('start')
        click('check')
        expect_view('running', t2)
        click('disconnect')
        expect_view('disconnected', t2)
        self.assertEqual(control('finish')['status'], 'canceled')
        expect_view('disconnected', t2)
        page.reload()
        click('load')
        expect_view('read-only', t2)
        expect(page.locator('#refresh')).to_be_disabled()
        expect(page.locator('#disconnect')).to_be_disabled()
        control('revoke-read')
        click('load')
        expect_view('hidden')
        expect(page.locator('#refresh')).to_be_disabled()
        login('fx-foreign')
        click('load')
        expect_view('hidden')
        login('fx-revoked')
        click('load')
        expect_view('hidden')
        expect(page.locator('#check')).to_be_disabled()
        self.assertEqual(errors, [])

    def test_private_drilldown_discards_stale_and_delayed_success(self):
        origin = self.start_node_fixture('private_billing_actions_browser.cjs')
        context = self.browser.new_context(locale='en-US')
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(10_000)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))

        def cookie(value):
            context.add_cookies([{
                'name': 'atlas-action-session', 'value': value, 'url': origin, 'httpOnly': True,
            }])

        def publish(command):
            request = Request(origin + '/__control?command=' + command, method='POST',
                              headers={'X-Atlas-Fixture-Control': 'yes'})
            with urlopen(request, timeout=8) as response:
                self.assertEqual(json.load(response)['status'], 'completed')

        def click(id):
            page.locator('#' + id).click()

        def view(state, total='', rows=''):
            expect(page.locator('#view-status')).to_have_text(state)
            expect(page.locator('#total')).to_have_text(total)
            expect(page.locator('#rows')).to_have_text(rows)

        cookie('fx-operator')
        page.goto(origin + '/detail-view')
        click('overview-load')
        view('ready', '100')
        publish('correction')
        # The request reaches the server after the correction. Its 409 triggers
        # a fresh overview without applying a detail from the old revision.
        click('detail-load')
        view('ready', '105')
        click('detail-load')
        view('detail-ready', '105', '70,35')

        # This time the old request already succeeded before publication.
        click('hold')
        click('detail-load')
        expect(page.locator('#held')).to_have_text('held')
        publish('newer')
        click('overview-load')
        view('ready', '110')
        click('detail-load')
        view('detail-ready', '110', '70,40')
        expect(page.locator('#asked-offset')).to_have_text('0')
        click('release')
        expect(page.locator('#held')).to_have_text('released')
        view('detail-ready', '110', '70,40')

        cookie('fx-revoked')
        click('detail-load')
        view('hidden')
        expect(page.locator('#detail-load')).to_be_disabled()
        self.assertEqual(errors, [])

    def test_samples_save_reopen_download_demo_isolation_and_clear(self):
        self.choose([ROOT / 'mock_aws_cur_iaas_heavy_named20251122.csv', ROOT / 'mock_gcp_billing.csv'])
        expect(self.page.locator('#format-0')).to_have_value('aws')
        expect(self.page.locator('#format-1')).to_have_value('gcp')
        self.page.locator('#currency-assumption').fill('USD')
        self.validate()
        expect(self.page.locator('#preview-metrics')).to_contain_text('$233,951.95')
        expect(self.page.locator('#validation-summary')).to_contain_text('1,203')
        self.page.screenshot(path=str(self.artifacts / 'import-preview-desktop.png'), full_page=True)
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$233,951.95')
        expect(self.page.locator('#kpi-wasted')).to_have_text('Unavailable')
        expect(self.page.locator('#iac-download')).to_be_disabled()
        expect(self.page.locator('#chart-status')).to_contain_text('Cost tables and analysis remain available')
        expect(self.page.locator('#import-status')).to_contain_text('saved only in this browser')
        self.page.reload()
        expect(self.page.locator('#kpi-total')).to_have_text('$233,951.95')
        self.page.locator('.report-actions summary').click()
        with self.page.expect_download() as download_info:
            self.page.locator('#download-imported-report').click()
        report = json.loads(Path(download_info.value.path()).read_text())
        self.assertFalse(report['sampleData'])
        self.assertEqual(report['analysis']['rowCount'], 1203)
        self.assertEqual(report['analysis']['importMethod'], 'browser')
        self.assertAlmostEqual(report['analysis']['reconciliation']['sourceTotal'], 233951.9462)
        self.assertAlmostEqual(report['analysis']['reconciliation']['difference'], 0.0038)
        self.page.goto(self.origin + '/dashboard_demo.html')
        expect(self.page.locator('#mode-badge-header')).to_contain_text('DEMO DATA')
        self.page.goto(self.origin + '/dashboard.html')
        expect(self.page.locator('#kpi-total')).to_have_text('$233,951.95')
        self.page.locator('.report-actions summary').click()
        self.page.locator('#clear-imported-report').click()
        self.page.wait_for_url('**/import.html')
        self.assertIsNone(self.page.evaluate('ReportStore.get()'))
        self.page.goto(self.origin + '/dashboard.html?source=import')
        expect(self.page.locator('main')).to_contain_text('Your imported report is not available')

    def test_custom_mapping_safe_labels_and_stale_preview(self):
        dangerous = '<img src=x onerror="window.injected=true">'
        text = io.StringIO()
        writer = csv.writer(text)
        writer.writerow(['Charge', 'Owner', 'Group', 'Currency', 'Service'])
        writer.writerow(['12.34', dangerous, 'core', 'EUR', 'Compute Engine'])
        self.choose([{'name': 'custom.csv', 'mimeType': 'text/csv', 'buffer': text.getvalue().encode()}])
        self.validate()
        expect(self.page.locator('#validation-errors')).to_contain_text('Choose the column containing the cost amount')
        expect(self.page.locator('#open-report')).to_be_disabled()
        self.page.locator('#back-mappings').click()
        self.page.locator('#map-0-cost').select_option('Charge')
        self.page.locator('#map-0-product').select_option('Owner')
        self.page.locator('#map-0-platform').select_option('Group')
        self.page.locator('#provider-0').select_option('gcp')
        self.validate()
        expect(self.page.locator('#preview-metrics')).to_contain_text('€12.34')
        self.page.locator('#acknowledge').check()
        self.page.locator('#back-mappings').click()
        self.page.locator('#map-0-cost').select_option('Owner')
        self.validate()
        expect(self.page.locator('#open-report')).to_be_disabled()
        expect(self.page.locator('#error-rows')).to_contain_text('finite numeric amount')
        self.page.locator('#back-mappings').click()
        self.page.locator('#map-0-cost').select_option('Charge')
        self.validate()
        self.accept()
        self.page.locator('nav a').filter(has_text='Product').click()
        expect(self.page.locator('#table-products')).to_contain_text(dangerous)
        self.assertEqual(self.page.locator('#table-products img').count(), 0)
        self.assertFalse(self.page.evaluate('Boolean(window.injected)'))

    def test_invalid_import_preserves_previous_report_and_duplicate_rejection(self):
        self.page.evaluate('ReportStore.save({marker: "previous-report"})')
        self.choose([{'name':'mixed.csv', 'mimeType':'text/csv', 'buffer':b'Cost,Currency\n1,USD\n2,EUR'}])
        self.validate()
        expect(self.page.locator('#error-rows')).to_contain_text('Cannot combine USD, EUR')
        expect(self.page.locator('#download-report')).to_be_disabled()
        self.assertEqual(self.page.evaluate('ReportStore.get()'), {'marker':'previous-report'})
        self.page.goto(self.origin + '/import.html')
        payload = b'Cost,Currency\n1,USD'
        self.choose([{'name':name, 'mimeType':'text/csv', 'buffer':payload} for name in ['first.csv','renamed.csv']])
        self.validate()
        expect(self.page.locator('#error-rows')).to_contain_text('identical contents')
        expect(self.page.locator('#open-report')).to_be_disabled()

    def test_focus_provider_roles_are_not_guessed(self):
        self.choose([{'name': 'roles.csv', 'mimeType': 'text/csv', 'buffer':
                      b'BilledCost,BillingCurrency,HostProviderName,ServiceProviderName\n75,USD,Google Cloud,Google Cloud\n25,USD,Google Cloud,Marketplace Seller'}])
        role = self.page.locator('#map-0-provider')
        expect(role).to_have_value('')
        self.validate()
        expect(self.page.locator('#warning-list')).to_contain_text('Choose the Cloud provider column explicitly')
        self.page.locator('#back-mappings').click()
        role.select_option('ServiceProviderName')
        self.validate()
        expect(self.page.locator('#warning-list')).to_contain_text('do not identify the infrastructure host')
        expect(self.page.locator('#source-rows')).to_contain_text('100')

    def test_focus_billing_entity_labels_survive_preview_and_saved_dashboard(self):
        self.choose([{'name': 'entities.csv', 'mimeType': 'text/csv', 'buffer':
                      b'BilledCost,BillingCurrency,ServiceProviderName,ResourceId\n'
                      b'75,USD,Vercel,platform\n25,USD,<b>Database Seller</b>,db\n-5,USD,,credit'}])
        self.page.locator('#map-0-provider').select_option('ServiceProviderName')
        self.validate()

        def assert_labels():
            panel = self.page.locator('#focus-entities')
            expect(panel).to_be_visible()
            expect(panel.get_by_role('row', name='service provider Vercel $75.00')).to_be_visible()
            expect(panel.get_by_role('row', name='service provider <b>Database Seller</b> $25.00')).to_be_visible()
            expect(panel.locator('tbody b')).to_have_count(0)
            expect(panel.get_by_role('row', name='service provider No label supplied -$5.00')).to_be_visible()

        assert_labels()
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$95.00')
        assert_labels()
        self.page.reload()
        assert_labels()
        self.page.goto(self.origin + '/dashboard_demo.html')
        expect(self.page.locator('#focus-entities')).to_be_hidden()

    def test_focus_fractional_entity_costs_survive_dashboard_reload(self):
        for currency, charge, credit, total in [('USD', '0.004', '-0.0005', '$0.01'), ('JPY', '0.49', '-0.05', '¥1')]:
            self.page.goto(self.origin + '/import.html')
            rows = ''.join(f'{charge},{currency},Seller {i}\n' for i in range(3))
            body = f'BilledCost,BillingCurrency,ServiceProviderName\n{rows}{credit},{currency},Credit\n'
            self.choose([{'name': 'entity.csv', 'mimeType': 'text/csv', 'buffer': body.encode()}])
            self.page.locator('#map-0-provider').select_option('ServiceProviderName')
            self.validate()

            def assert_amounts():
                cells = self.page.locator('#focus-entity-rows')
                expect(cells.get_by_text(f'{charge} {currency}', exact=True)).to_have_count(3)
                expect(cells.get_by_text(f'−{credit[1:]} {currency}', exact=True)).to_be_visible()

            assert_amounts()
            self.accept()
            expect(self.page.locator('#kpi-total')).to_have_text(total)
            self.page.reload()
            assert_amounts()

    def test_focus_seller_and_host_stay_distinct_in_adoption(self):
        def fixture(role, cost, resource):
            body = (f'BilledCost,BillingCurrency,{role},ResourceId,SubAccountId,RegionId,ServiceName\n'
                    f'{cost},USD,AWS,{resource},123456789012,us-east-1,AmazonEC2')
            return {'name': role + '.csv', 'mimeType': 'text/csv', 'buffer': body.encode()}

        seller, host = 'i-0123456789abcdef0', 'i-1123456789abcdef0'
        self.choose([fixture('ServiceProviderName', 10, seller), fixture('HostProviderName', 90, host)])
        self.page.locator('#map-0-provider').select_option('ServiceProviderName')
        self.page.locator('#map-1-provider').select_option('HostProviderName')
        self.validate()
        self.accept()
        expect(self.page.locator('#kpi-total')).to_have_text('$100.00')
        self.page.locator('.page-actions').get_by_role('link', name='Adopt into IaC').click()
        expect(self.page.locator('#metrics')).to_contain_text('1 ready')
        expect(self.page.locator('#resource-rows')).to_contain_text('not the infrastructure host')
        expect(self.page.get_by_role('checkbox', name=f'Select {seller}')).to_be_disabled()
        expect(self.page.get_by_role('checkbox', name=f'Select {host}')).to_be_enabled()
        self.page.locator('#select-ready').click()
        with self.page.expect_download() as info:
            self.page.locator('#download-package').click()
        with zipfile.ZipFile(info.value.path()) as package:
            manifest = json.loads(package.read('candidates.json'))
        self.assertEqual([r['resourceId'] for r in manifest['resources']], [host])

    def test_focus_cost_basis_tracks_canonical_mapping(self):
        self.choose([{'name': 'focus.csv', 'mimeType': 'text/csv',
                      'buffer': b'BilledCost,EffectiveCost,CustomAmount,BillingCurrency\n25,75,60,USD'}])
        cost = self.page.locator('#map-0-cost')
        basis = self.page.locator('#basis-0')
        expect(basis).to_have_value('billed')
        expect(basis).to_be_disabled()
        cost.select_option('EffectiveCost')
        expect(basis).to_have_value('effective')
        expect(basis).to_be_disabled()
        cost.select_option('CustomAmount')
        expect(basis).to_be_enabled()
        basis.select_option('billed')
        cost.select_option('EffectiveCost')
        self.validate()
        expect(self.page.locator('#validation-badge')).to_have_text('READY TO REVIEW')
        expect(self.page.locator('#source-rows')).to_contain_text('effective')
        expect(self.page.locator('#source-rows')).to_contain_text('75')

    def test_mobile_mapping_preview_and_storage_failure_keeps_download(self):
        self.page.set_viewport_size({'width':390,'height':844})
        self.choose([{'name':'mobile.csv','mimeType':'text/csv','buffer':b'Cost,Product,Currency\n42,api,USD'}])
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
        self.page.screenshot(path=str(self.artifacts / 'import-mapping-mobile.png'), full_page=True)
        self.validate()
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
        self.page.screenshot(path=str(self.artifacts / 'import-preview-mobile.png'), full_page=True)
        self.page.locator('#acknowledge').check()
        self.page.evaluate('() => { ReportStore.save = async () => { throw new Error("Browser storage is full"); }; }')
        self.page.locator('#open-report').click()
        expect(self.page.locator('#error')).to_contain_text('Browser storage is full')
        expect(self.page.locator('#download-report')).to_be_enabled()
        with self.page.expect_download() as download_info:
            self.page.locator('#download-report').click()
        self.assertEqual(json.loads(Path(download_info.value.path()).read_text())['TotalBilledCost'], 42)

    def test_file_errors_and_remove_retry(self):
        self.page.locator('#billing-files').set_input_files({'name':'broken.csv','mimeType':'text/csv','buffer':b'Cost,Product\n1,"unterminated'})
        self.page.locator('#read-files').click()
        expect(self.page.locator('#error')).to_contain_text('closing quote')
        expect(self.page.locator('#step-1')).to_be_visible()
        self.page.get_by_role('button',name='Remove broken.csv').click()
        expect(self.page.locator('#read-files')).to_be_disabled()
        self.choose([{'name':'fixed.csv','mimeType':'text/csv','buffer':b'Cost,Product\n1,app'}])
        self.validate()
        expect(self.page.locator('#validation-badge')).to_have_text('READY TO REVIEW')


if __name__ == '__main__':
    unittest.main(verbosity=2)
