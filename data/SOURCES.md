# Historical inputs and limits

## Monthly P2PK spending

The first post by [shridlock on Delving Bitcoin, topic 3199](https://delvingbitcoin.org/t/2009-a-5-year-exit-for-the-early-p2pk-coins-instead-of-a-freeze-and-p2pk-spend-stats-2018-2026/3199) reports monthly spending from pay-to-public-key inputs. The author used the pubkey category of bigquery-public-data.crypto_bitcoin.inputs and dated the source table 4 December 2026. We transcribed only the UTC month and BTC spent for the eight complete years from January 2018 through December 2025. Each value has two decimals. Grouping commas have been removed. Month labels and totals are stored as ASCII CSV with LF endings.

[The bundled file](p2pk_monthly.csv) has 96 rows totaling 48,550.20 BTC. The first column is the month, the second is the weight for that month in the replay. Rounding to hundredths can affect the sum by up to 0.48 BTC. Gross input flows can count value repeatedly and include fees, change and transfers to the same owner. This exercise measures timing under specified rules. It cannot estimate the inventory of lost bitcoin or identify ownership.

## Optional source audit

From the repository root, run `python3 src/fetch_history.py` to compare the published table with the bundled series, or `make fetch` to save the full table and the HTML as well. A saved copy works offline with `python3 src/fetch_history.py --full --html /path/to/post.html`. The program only writes to the ignored `downloads/` directory.

The source snapshot contains 107 complete months through November 2026 and a partial December row through 4 December. The four-column export retains that row's label and preserves both BTC columns and the input count. It removes numeric grouping commas. The HTML preserves the source as downloaded. Only the 96 weights used in the paper are checked against the pinned digest. Later revisions to the source may affect other rows. A mismatch fails the audit without replacing the study inputs.

[SHA256SUMS](SHA256SUMS) lists the reference hashes. Check them from the repository root with `shasum -a 256 -c data/SHA256SUMS`. We verified the source table as published. No paid query or independent blockchain scan was run.

The author credits shridlock for the monthly figures and methodology. We found no explicit open license for the source table. The project licenses do not apply to these third-party observations or to material retrieved by the optional downloader.

## Stock observations

The two sources in aggregates.csv overlap. Never sum snapshots, or add a total row to its constituents. Missing counts are unused values.

1. [Faycal, Delving Bitcoin topic 3637, 13 December 2026](https://delvingbitcoin.org/t/3637) (faycal2026data). At height 978,959, use the four Part 1 P2PK creation vintages and their reported total of 1,702,868.79 BTC. The first three rows sum to 1,690,600.40 BTC. Part 3 supplies the output count of 44,331. We use the combined 2012 onward row in Part 1 because the more finely split figures in Part 3 differ by 0.01 BTC at published precision.
2. [Saurabh Kumar and Marisha Sahay, arXiv:2612.26891v1, 16 December 2026](https://arxiv.org/html/2612.26891v1) (kumar2026data). Table V supplies the P2PK row for heights 978,255, 979,480 and 980,056. This is a descriptive extension beyond their main sample. Differences are 20,200 BTC in 1,225 blocks and 50 BTC in 576 blocks. These are net declines including new output creation. They cannot be interpreted as redemptions or sales.

## Rights and attribution

The file aggregates.csv combines selected numerical observations from the two cited sources, with column names, vintage labels, source identifiers and formatting adapted here. These materials retain their own terms.

- Faycal, [exposure census](https://github.com/FF-GardenFn/shrincs-plus-research/tree/main/proposal/background/migration/exposure-census). The project identifies [Apache 2.0](../licenses/Faycal-APACHE-2.0.txt) and provides an [upstream notice](../licenses/Faycal-NOTICE.md). We transcribed the rounded totals and combined the later vintages as reported in the post.
- Saurabh Kumar and Marisha Sahay, [aggregate data](https://github.com/bitcoindatalabs/pq-exposure-migration), copyright 2026 Saurabh Kumar and Marisha Sahay, [MIT](../licenses/Kumar-Sahay-MIT.txt). We use the three rounded observations printed in Table V.

## Reproduction

Run `python3 src/history.py` from the project root. The standard library suffices. The script checks both stocks and monthly totals before writing results/history.csv. The script uses equal synthetic months. Phase 0, 0.5 and 1 denote start, midpoint and end. The main table uses the historical order with phase 0.5. The uniform profile spreads the sample sum equally over all months. Ascending and descending order are permutation bounds. Each profile, date convention and half-share time has its own matching constant share q. Total contributions equal volume times one minus q in each row.

The first 24 sample months are held together for timing comparisons, including in the end-of-month sensitivity. Early fractions divide their deposits by all deposits over 96 months. Mean dates weight months by deposits under the stated split. Lag subtracts the mean date of the matched constant rule from that under the hyperbolic rule. These deposit measures exclude interest, payouts, queues and behavioral response. The separate replay script models payouts. The replay uses historical volumes as synthetic face values, without identification of the initial at-risk cohort.

## Optional SQL cross-check

The [Google Cloud catalog](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/bundles/crypto_bitcoin/tables/inputs.md) documents script type, value, spent transaction hash and output index. The metadata alone do not establish that the input type matches the previous output on every row. The optional file check_monthly.sql provides an aggregate cross-check against the corresponding outputs and flags missing, duplicate, inconsistent and omitted matches. This query was not executed, may incur large charges and is excluded from all build targets. It checks internal agreement between tables from one source, not the integrity of an independent node scan. The 2018 through 2025 sample should be reconciled before the optional extra 11 months.

For the monthly midpoint comparisons in Supplement S5.2, select phase = 0.5 in results/replay.csv. At T = 12, compare paid24_btc across rules for the historical profile. Subtract the constant rule's mean_date from the hyperbolic rule's mean_date separately for historical, omit_top5 and uniform to reproduce the three collection delays in months.

## Phone collection scenario

The only external numerical input for the phone exercise is 0.57 at EUR 5 among Italian respondents who reported being sensitive to financial incentives for smartphone disposal. See [ECOSWEEE, D2.2 Report on consumer consultation, Italy, pp. 24 and 25, questions 18 and 19](https://www.ecosweee-life.eu/wp-content/uploads/2023/12/ECOSWEEE-D2.2_Report-on-consumer-consultation.pdf#page=25). This is a conditional stated preference. The package includes no respondent records, tables or figures from the survey. The contact counts, budget, deadlines, feedback bounds and response functions in src/takeback.py and src/survey_shapes.py are model assumptions. All monetary costs and counts in the two output tables are simulated.
