# Cloud Cost Atlas demo: no cloud account required

Start from the [public Vercel homepage](https://cloud-cost-atlas-demo.vercel.app/). No Git checkout, install, or sign-in is needed. Use a fresh browser profile or private window so you do not replace a report or invoice history you want to keep. Use synthetic files for a public presentation.

**Two-minute version: show who owns the spend.**

1. From the homepage, select **Explore the demo** to open the sample dashboard. Point out the **DEMO DATA** label.
2. In the platform chart, select **PlatformE**. Open **Product costs** to show which products drive the selected platform's spend. Remove the platform filter to get back to the full sample.
3. Say: “This is sample data. The demo answers where the spend went and which product owns it. Next I can show the same analysis on a CSV.”

**Five-minute version: show a bill and its correction.**

Before presenting, download the [original synthetic AWS CSV](../tests/fixtures/cur/synthetic.csv) and the [corrected CSV](demo/aws-corrected.csv). Use a fresh browser profile or window with separate storage, so you do not replace a real imported report. If downloads or browser storage are unavailable, stay on the sample dashboard.

1. Open **Import your billing** on the current [GitHub Pages build](https://emahgerefteh11.github.io/MyProduct/). Choose **only** the original file, select **Review mappings**, and leave the detected AWS mapping and currency as-is. Select **Validate & preview**, acknowledge the review, then select **Open dashboard**.
2. The total is **$100**. Payments owns **$70** ($80 of storage less a $10 credit); **$30** of compute has no product tag and stays unallocated. Open **Report actions → Download report JSON** if someone wants to inspect the allocation. The import stays in that browser, not in a hosted AWS account.
3. To show a correction, choose **Report actions → Import a new report** and import **only** the corrected file. It replaces the saved browser report: **$105** total, **$70** Payments and **$35** unallocated. Do not select both files together; they are revisions of the same bill, not two independent bills.
4. After the demo, clear the sample import via **Report actions → Clear imported report**, or close the disposable browser profile.

**What isn't live yet:** These steps show sample and manual upload. The AWS connector retry, revision and disconnect behavior has passed synthetic checks, but the public demo is not connected to AWS. A private deployment with an approved AWS export is a separate pilot.

## Three-minute GCP walkthrough: compare two months on the public demo

Download [October](https://cloud-cost-atlas-demo.vercel.app/docs/demo/gcp-october.csv), [November](https://cloud-cost-atlas-demo.vercel.app/docs/demo/gcp-november.csv), and the [October correction](https://cloud-cost-atlas-demo.vercel.app/docs/demo/gcp-october-corrected.csv) before presenting.

1. From the [homepage](https://cloud-cost-atlas-demo.vercel.app/), select **Import your billing**. Choose October alone, then **Review mappings** and **Validate & preview**. In **Billing account or export scope** enter `Atlas demo`, acknowledge the warnings, and select **Save invoice month**. October remains October even though one row describes September usage.
2. Reload the import page and repeat for November under the same scope. Under **Compare Google Cloud invoices**, select **October** in **Earlier invoice** and **November** in **Later invoice**. Show **$100 in October**, **$130 in November**, and a **+$30** change.
3. Import only the October correction. Use the same scope and confirm that it replaces October. The comparison now shows **$105 versus $130**, a **+$25** change. Refresh to show both periods are retained; reselect October and November if needed. Saving invoice history does not change the current dashboard report.
4. Remove the two demo months afterward, or close the disposable browser session. This workflow does not connect to BigQuery.

The public Vercel demo is versioned separately from the Pages build. Saved reports and invoice history belong to the browser and site where they were created. Opening the other site does not move or erase them.
