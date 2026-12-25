-- The timed half of the SIFT1M comparison, and its report. Run by
-- scripts/bench_ann.sh once ann.sql has built the indexes and the recall of every
-- point is in ann_recall.

\set ON_ERROR_STOP on

-- Not kept, so the first point measured does not pay to fill the cache.
CALL measure_brindle(64, :timed);
CALL measure_pgvector(64, :timed);
TRUNCATE ann_passes;

-- Three passes, because queries per second is a mean and one stall dents it; the
-- median pass is reported. The engines alternate point by point, so slow drift on
-- the machine falls on both.
SELECT format('CALL measure_%s(%s, %s)', engine, ef, :timed)
FROM generate_series(1, 3) pass, ann_points
ORDER BY pass, ef, engine \gexec

DO $$
BEGIN
    IF EXISTS (SELECT engine, ef FROM ann_points EXCEPT SELECT engine, ef FROM ann_recall) THEN
        RAISE EXCEPTION 'a point has no recall figure';
    END IF;
END $$;

CREATE TABLE ann_results AS
SELECT engine, ef, r.recall,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY qps) AS qps,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY p50_ms) AS p50_ms,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY p95_ms) AS p95_ms,
       min(qps) AS qps_min, max(qps) AS qps_max
FROM ann_passes JOIN ann_recall r USING (engine, ef)
GROUP BY engine, ef, r.recall;

\echo ''
\echo '=== build (seconds; Brindle is single-threaded) ==='
SELECT engine, round(seconds::numeric, 1) AS seconds, pg_size_pretty(bytes) AS index_size
FROM ann_builds ORDER BY engine;

\echo ''
\echo '=== recall against queries per second, one connection, median of 3 passes ==='
SELECT engine, ef, round(recall::numeric, 4) AS recall, round(qps::numeric, 0) AS qps,
       round(p50_ms::numeric, 3) AS p50_ms, round(p95_ms::numeric, 3) AS p95_ms,
       round(qps_min::numeric, 0) AS slowest_pass, round(qps_max::numeric, 0) AS fastest_pass
FROM ann_results ORDER BY engine, ef;

COPY (SELECT engine, ef, recall, qps, p50_ms, p95_ms FROM ann_results ORDER BY engine, ef)
    TO :'chart_csv' WITH (FORMAT csv, HEADER);
