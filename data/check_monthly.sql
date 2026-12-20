-- Optional independent audit of monthly aggregates. Standard SQL for BigQuery.
-- Review the estimated bytes billed before use. Never run by make.
-- The historical table is a snapshot. Revisions to public data are possible.
-- Check both directions of classification and missing links. No keys or IDs
-- are returned. Count ambiguous outpoint matches once, flagged separately.
WITH spend AS (
 SELECT DATE_TRUNC(DATE(block_timestamp), MONTH) AS month,
        spent_transaction_hash AS prev_tx, spent_output_index AS prev_n,
        type AS input_type, value AS sats
 FROM `bigquery-public-data.crypto_bitcoin.inputs`
 WHERE block_timestamp >= TIMESTAMP('2018-01-01')
   AND block_timestamp < TIMESTAMP('2026-12-01')
   AND spent_transaction_hash IS NOT NULL
), prior_output AS (
 SELECT transaction_hash AS prev_tx, `index` AS prev_n, COUNT(*) AS copies,
        ANY_VALUE(type) AS prev_type, ANY_VALUE(value) AS prev_sats
 FROM `bigquery-public-data.crypto_bitcoin.outputs`
 WHERE block_timestamp < TIMESTAMP('2026-12-02')
 GROUP BY prev_tx, prev_n
)
SELECT month,
       COUNTIF(input_type = 'pubkey') AS input_n,
       SUM(IF(input_type = 'pubkey', sats, 0)) / 100000000 AS input_btc,
       SUM(IF(input_type = 'pubkey' AND sats >= 5000000000, sats, 0)) / 100000000 AS big_input_btc,
       COUNTIF(input_type = 'pubkey' AND copies IS NULL) AS missing,
       COUNTIF(input_type = 'pubkey' AND copies > 1) AS ambiguous,
       COUNTIF(copies = 1 AND input_type = 'pubkey'
               AND (prev_type IS DISTINCT FROM 'pubkey' OR sats IS DISTINCT FROM prev_sats)) AS inconsistent,
       COUNTIF(copies = 1 AND prev_type = 'pubkey' AND input_type IS DISTINCT FROM 'pubkey') AS omitted,
       SUM(IF(copies = 1 AND prev_type = 'pubkey', prev_sats, 0)) / 100000000 AS unique_join_btc
FROM spend LEFT JOIN prior_output USING (prev_tx,prev_n)
GROUP BY month ORDER BY month;
