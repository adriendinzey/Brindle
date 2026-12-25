-- Recall against queries per second on a public dataset with published ground
-- truth: the standard way ANN indexes are compared.
--
-- Run by scripts/bench_ann.sh in three steps. It loads ann_base (id, embedding),
-- ann_query and ann_truth (id, ids); this file builds the indexes and defines the
-- procedures; the script calls the recall ones on several connections at once,
-- since recall does not depend on timing; ann_sweep.sql then does the timing with
-- the machine to itself. Not a CI gate: timing on a shared runner is noise.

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
CREATE TABLE ann_recall (engine text, ef int, recall double precision);
CREATE TABLE ann_passes (
    engine text, ef int, qps double precision,
    p50_ms double precision, p95_ms double precision
);

-- pgvector gets room to build in memory, as in the other comparisons here; it
-- falls back to a slower and worse build otherwise, and says so. Brindle ignores
-- the setting.
SET maintenance_work_mem = '2GB';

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

ALTER TABLE ann_base ADD PRIMARY KEY (id);
ALTER TABLE ann_query ADD PRIMARY KEY (id);
ALTER TABLE ann_pgv_query ADD PRIMARY KEY (id);

-- Two procedures per engine: recall_* runs every query and counts hits,
-- measure_* times the first so many.
--
-- They are generated so that each query's plan is made once and reused, as a
-- prepared statement's is. Planning takes 0.1 to 0.2 ms here, the same for both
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
CREATE PROCEDURE prepare_%1$s(ef int) LANGUAGE plpgsql AS $body$
DECLARE
    q record;
    line text;
    uses_index bool := false;
BEGIN
    PERFORM set_config('%5$s', ef::text, false), set_config('enable_seqscan', 'off', false);
    -- Checked before anything is measured: a sequential scan would report perfect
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
END $body$
        $make$, e.column1, e.column2, e.column3, e.column4, e.column5,
            current_setting('bench.k')::int);

        EXECUTE format($make$
CREATE PROCEDURE recall_%1$s(ef int) LANGUAGE plpgsql AS $body$
DECLARE
    q record;
    found int[];
    hits bigint := 0;
    n bigint := 0;
BEGIN
    CALL prepare_%1$s(ef);
    FOR q IN
        SELECT p.id, p.embedding, v.embedding AS exact, t.distance
        FROM %3$I p JOIN ann_query v USING (id) JOIN ann_kth t USING (id)
    LOOP
        SELECT array_agg(s.id) INTO found
        FROM (SELECT id FROM %2$I ORDER BY embedding <-> q.embedding LIMIT %4$s) s;
        hits := hits + (
            SELECT count(*) FROM ann_base b
            WHERE b.id = ANY (found)
              AND brindle_vector_l2_distance(q.exact, b.embedding) <= q.distance);
        n := n + 1;
    END LOOP;
    INSERT INTO ann_recall VALUES ('%1$s', ef, hits::float8 / (n * %4$s));
END $body$
        $make$, e.column1, e.column2, e.column3, current_setting('bench.k')::int);

        EXECUTE format($make$
CREATE PROCEDURE measure_%1$s(ef int, queries int) LANGUAGE plpgsql AS $body$
DECLARE
    q record;
    found int[];
    started timestamptz;
    ms double precision[] := '{}';
BEGIN
    CALL prepare_%1$s(ef);
    FOR q IN SELECT embedding FROM %3$I ORDER BY id LIMIT queries LOOP
        started := clock_timestamp();
        SELECT array_agg(s.id) INTO found
        FROM (SELECT id FROM %2$I ORDER BY embedding <-> q.embedding LIMIT %4$s) s;
        ms := ms || (extract(epoch FROM clock_timestamp() - started) * 1000)::float8;
    END LOOP;
    INSERT INTO ann_passes
    SELECT '%1$s', ef, 1000 * count(*) / sum(t),
           percentile_cont(0.5) WITHIN GROUP (ORDER BY t),
           percentile_cont(0.95) WITHIN GROUP (ORDER BY t)
    FROM unnest(ms) t;
END $body$
        $make$, e.column1, e.column2, e.column3, current_setting('bench.k')::int);
    END LOOP;
END $do$;

-- The points to measure. A scan returns at most ef_search rows, so points below k
-- would measure that and not the graph.
CREATE TABLE ann_points AS
SELECT engine, ef
FROM unnest(ARRAY[16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]) ef,
     unnest(ARRAY['brindle', 'pgvector']) engine
WHERE ef >= :k;
VACUUM ANALYZE ann_query;
VACUUM ANALYZE ann_pgv_query;
