-- The timed half of the SIFT1M comparison, and its report. Run by
-- scripts/bench_ann.sh once ann.sql has built the indexes and the recall of every
-- point is in ann_recall. Can be run again on the same database.
--
-- Two things keep other work on the machine out of the result. The engines take
-- turns query by query, so whatever slows one slows the other. And every query is
-- timed once in each of five passes over the whole sweep, minutes apart, and
-- counts at its median, so a burst of load that spoils a pass or two is dropped.

\set ON_ERROR_STOP on

DROP TABLE IF EXISTS ann_times, ann_results;
CREATE TABLE ann_times (engine text, ef int, pass int, query int, ms double precision);

-- Generated so that each query's plan is made once and reused, as a prepared
-- statement's is. Planning takes 0.1 to 0.2 ms here, the same for both engines, and
-- would hide part of the difference between them. Two things are needed for the
-- reuse: the SQL written out in the body (EXECUTE plans every time), and k as a
-- literal. With LIMIT a variable, Postgres costs the generic plan for a tenth of the
-- table and never prefers it.
SELECT format($make$
CREATE OR REPLACE PROCEDURE measure(ef int, pass int, queries int) LANGUAGE plpgsql AS $body$
DECLARE
    q record;
    found int[];
    t0 timestamptz;
    t1 timestamptz;
    t2 timestamptz;
    ids int[] := '{}';
    brindle float8[] := '{}';
    pgvector float8[] := '{}';
BEGIN
    CALL prepare_brindle(ef);
    CALL prepare_pgvector(ef);
    FOR q IN
        SELECT b.id, b.embedding AS for_brindle, p.embedding AS for_pgvector
        FROM ann_query b JOIN ann_pgv_query p USING (id)
        ORDER BY b.id LIMIT queries
    LOOP
        t0 := clock_timestamp();
        SELECT array_agg(s.id) INTO found
        FROM (SELECT id FROM ann_base ORDER BY embedding <-> q.for_brindle LIMIT %1$s) s;
        t1 := clock_timestamp();
        SELECT array_agg(s.id) INTO found
        FROM (SELECT id FROM ann_pgv ORDER BY embedding <-> q.for_pgvector LIMIT %1$s) s;
        t2 := clock_timestamp();
        ids := ids || q.id;
        brindle := brindle || (extract(epoch FROM t1 - t0) * 1000)::float8;
        pgvector := pgvector || (extract(epoch FROM t2 - t1) * 1000)::float8;
    END LOOP;
    INSERT INTO ann_times
    SELECT 'brindle', ef, pass, u.id, u.ms FROM unnest(ids, brindle) u(id, ms)
    UNION ALL
    SELECT 'pgvector', ef, pass, u.id, u.ms FROM unnest(ids, pgvector) u(id, ms);
END $body$
$make$, :k) \gexec

-- Not kept, so the first point measured does not pay to fill the cache.
CALL measure(64, 0, :timed);

SELECT format('CALL measure(%s, %s, %s)', ef, pass, :timed)
FROM generate_series(1, 5) pass, (SELECT DISTINCT ef FROM ann_points) p
ORDER BY pass, ef \gexec
DELETE FROM ann_times WHERE pass = 0;

DO $$
BEGIN
    IF EXISTS (SELECT engine, ef FROM ann_points EXCEPT SELECT engine, ef FROM ann_recall) THEN
        RAISE EXCEPTION 'a point has no recall figure';
    END IF;
END $$;

-- passes_apart: how far the median latency of the slowest pass is above the
-- fastest's, in percent. Large means the machine was busy.
CREATE TABLE ann_results AS
WITH per_query AS (
    SELECT engine, ef, query, percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS ms
    FROM ann_times GROUP BY engine, ef, query
), per_pass AS (
    SELECT engine, ef, pass, percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS ms
    FROM ann_times GROUP BY engine, ef, pass
), spread AS (
    SELECT engine, ef, 100 * (max(ms) / min(ms) - 1) AS passes_apart
    FROM per_pass GROUP BY engine, ef
)
SELECT engine, ef, r.recall, 1000 / avg(ms) AS qps,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY ms) AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY ms) AS p95_ms,
       s.passes_apart
FROM per_query JOIN ann_recall r USING (engine, ef) JOIN spread s USING (engine, ef)
GROUP BY engine, ef, r.recall, s.passes_apart;

\echo ''
\echo '=== build (seconds; Brindle is single-threaded) ==='
SELECT engine, round(seconds::numeric, 1) AS seconds, pg_size_pretty(bytes) AS index_size
FROM ann_builds ORDER BY engine;

\echo ''
\echo '=== recall against queries per second, one connection, plans reused ==='
SELECT engine, ef, round(recall::numeric, 4) AS recall, round(qps::numeric, 0) AS qps,
       round(p50_ms::numeric, 3) AS p50_ms, round(p95_ms::numeric, 3) AS p95_ms,
       round(passes_apart::numeric, 0) AS passes_apart_pct
FROM ann_results ORDER BY engine, ef;

\echo ''
\echo '=== how much longer Brindle takes, by p50 and by mean ==='
SELECT b.ef, round((100 * (b.p50_ms / p.p50_ms - 1))::numeric, 1) AS p50_pct,
       round((100 * (p.qps / b.qps - 1))::numeric, 1) AS mean_pct
FROM ann_results b JOIN ann_results p USING (ef)
WHERE b.engine = 'brindle' AND p.engine = 'pgvector' ORDER BY ef;

COPY (SELECT engine, ef, recall, qps, p50_ms, p95_ms FROM ann_results ORDER BY engine, ef)
    TO :'chart_csv' WITH (FORMAT csv, HEADER);
