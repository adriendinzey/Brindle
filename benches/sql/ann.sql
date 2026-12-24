-- Recall against queries per second on a public dataset with published ground
-- truth: the standard way ANN indexes are compared.
--
-- Run by scripts/bench_ann.sh, which loads ann_base (id, embedding), ann_query
-- and ann_truth (id, ids) first. Not a CI gate: timing on a shared runner is
-- noise.

\set ON_ERROR_STOP on

SELECT set_config('bench.k', :'k', false) \g /dev/null

-- The same vectors in each engine's own type, so each scans its own table and
-- neither pays a cast per query.
CREATE TABLE ann_pgv (id int, embedding vector(128));
INSERT INTO ann_pgv SELECT id, embedding::text::vector FROM ann_base;
CREATE TABLE ann_pgv_query (id int, embedding vector(128));
INSERT INTO ann_pgv_query SELECT id, embedding::text::vector FROM ann_query;
VACUUM ANALYZE ann_base;
VACUUM ANALYZE ann_pgv;

CREATE TABLE ann_builds (engine text, seconds double precision, bytes bigint);
CREATE TABLE ann_passes (
    engine text, ef int, recall double precision, qps double precision,
    p50_ms double precision, p95_ms double precision
);

-- pgvector gets room to build in memory, as in the other comparisons here; it
-- falls back to a slower and worse build otherwise. Brindle ignores the setting.
SET maintenance_work_mem = '4GB';

CREATE PROCEDURE ann_build(engine text, ddl text, index_name text, workers int)
LANGUAGE plpgsql AS $$
DECLARE started timestamptz;
BEGIN
    PERFORM set_config('max_parallel_maintenance_workers', workers::text, false);
    EXECUTE 'DROP INDEX IF EXISTS ' || quote_ident(index_name);
    started := clock_timestamp();
    EXECUTE ddl;
    INSERT INTO ann_builds
    VALUES (engine, extract(epoch FROM clock_timestamp() - started),
            pg_relation_size(index_name::regclass));
END $$;

CALL ann_build('brindle', format(
    'CREATE INDEX ann_brindle_idx ON ann_base USING brindle (embedding) WITH (m = %s, ef_construction = %s)',
    :m, :efc), 'ann_brindle_idx', 0);
-- Serial first, for a like-for-like build time; the parallel build pgvector
-- would really use comes second and is the one queried.
CALL ann_build('pgvector (serial)', format(
    'CREATE INDEX ann_pgv_idx ON ann_pgv USING hnsw (embedding vector_l2_ops) WITH (m = %s, ef_construction = %s)',
    :m, :efc), 'ann_pgv_idx', 0);
CALL ann_build('pgvector (parallel)', format(
    'CREATE INDEX ann_pgv_idx ON ann_pgv USING hnsw (embedding vector_l2_ops) WITH (m = %s, ef_construction = %s)',
    :m, :efc), 'ann_pgv_idx', 2);

-- The distance of each query's true k-th neighbor. A returned row counts as a hit
-- when it is at least that near, not when its id is in the published list: SIFT's
-- integer vectors tie often, and either of two equally near rows is right. This
-- is the ann-benchmarks rule, tolerance included.
CREATE TABLE ann_kth AS
SELECT t.id, brindle_vector_l2_distance(q.embedding, b.embedding) + 1e-3 AS distance
FROM ann_truth t
JOIN ann_query q USING (id)
JOIN ann_base b ON b.id = t.ids[current_setting('bench.k')::int];
ALTER TABLE ann_kth ADD PRIMARY KEY (id);

-- One procedure per engine, so that each query's plan is made once and reused, as
-- a prepared statement's is. Planning takes about 0.2 ms here, the same for both
-- engines, and would hide part of the difference between them. Two things are
-- needed for the reuse: the SQL written out in the body (EXECUTE plans every
-- time), and k as a literal. With LIMIT a variable, Postgres costs the generic plan
-- for a tenth of the table and never prefers it.
DO $do$
DECLARE e record;
BEGIN
    FOR e IN VALUES
        ('brindle', 'ann_base', 'ann_query', 'ann_brindle_idx', 'brindle.ef_search'),
        ('pgvector', 'ann_pgv', 'ann_pgv_query', 'ann_pgv_idx', 'hnsw.ef_search')
    LOOP
        EXECUTE format($make$
CREATE PROCEDURE measure_%1$s(ef int) LANGUAGE plpgsql AS $body$
DECLARE
    k int := current_setting('bench.k')::int;
    q record;
    line text;
    uses_index bool := false;
    found int[];
    started timestamptz;
    ms double precision[] := '{}';
    hits bigint := 0;
BEGIN
    PERFORM set_config('%5$s', ef::text, false);
    -- Checked before anything is timed: a sequential scan would report perfect
    -- recall and the wrong thing's latency.
    FOR q IN SELECT embedding FROM %3$I LIMIT 1 LOOP
        FOR line IN EXPLAIN (COSTS OFF)
            SELECT id FROM %2$I ORDER BY embedding <-> q.embedding LIMIT %6$s
        LOOP
            uses_index := uses_index OR line LIKE '%%Index Scan using %4$s%%';
        END LOOP;
    END LOOP;
    IF NOT uses_index THEN
        RAISE EXCEPTION '%1$s at ef_search %% is not using %4$s', ef;
    END IF;

    FOR q IN SELECT id, embedding FROM %3$I ORDER BY id LOOP
        started := clock_timestamp();
        SELECT array_agg(s.id) INTO found
        FROM (SELECT id FROM %2$I ORDER BY embedding <-> q.embedding LIMIT %6$s) s;
        ms := ms || (extract(epoch FROM clock_timestamp() - started) * 1000)::float8;
        hits := hits + (
            SELECT count(*) FROM ann_base b, ann_query v, ann_kth t
            WHERE b.id = ANY (found) AND v.id = q.id AND t.id = q.id
              AND brindle_vector_l2_distance(v.embedding, b.embedding) <= t.distance);
    END LOOP;
    INSERT INTO ann_passes
    SELECT '%1$s', ef, hits::float8 / (count(*) * k), 1000 * count(*) / sum(t),
           percentile_cont(0.5) WITHIN GROUP (ORDER BY t),
           percentile_cont(0.95) WITHIN GROUP (ORDER BY t)
    FROM unnest(ms) t;
END $body$
        $make$, e.column1, e.column2, e.column3, e.column4, e.column5,
            current_setting('bench.k')::int);
    END LOOP;
END $do$;

ALTER TABLE ann_base ADD PRIMARY KEY (id);
ALTER TABLE ann_query ADD PRIMARY KEY (id);

SET enable_seqscan = off;
-- Untimed, so the first point measured does not pay to fill the cache.
CALL measure_brindle(64);
CALL measure_pgvector(64);
DELETE FROM ann_passes;

-- The whole sweep three times, because queries per second is a mean and one
-- stall somewhere in ten thousand queries dents it; the median pass is reported.
-- The engines alternate point by point, so slow drift on the machine falls on
-- both. A scan returns at most ef_search rows, so points below k would measure
-- that and not the graph.
SELECT format('CALL measure_%s(%s)', engine, ef)
FROM generate_series(1, 3) pass,
     unnest(ARRAY[16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]) ef,
     unnest(ARRAY['brindle', 'pgvector']) engine
WHERE ef >= :k
ORDER BY pass, ef, engine \gexec

CREATE TABLE ann_results AS
SELECT engine, ef, max(recall) AS recall,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY qps) AS qps,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY p50_ms) AS p50_ms,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY p95_ms) AS p95_ms,
       min(qps) AS qps_min, max(qps) AS qps_max, min(recall) AS recall_min
FROM ann_passes GROUP BY engine, ef;

-- Neither index changes between passes, so recall may not either.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM ann_results WHERE recall_min <> recall) THEN
        RAISE EXCEPTION 'recall moved between passes over an unchanged index';
    END IF;
END $$;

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
