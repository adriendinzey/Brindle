-- The index lives in its pages and nowhere else: a clean restart reads it back,
-- and a crash replays what the WAL recorded.
--
-- Nothing about an index is held in a backend between queries, so after a clean
-- restart — shared buffers written out by the shutdown checkpoint — every query
-- must answer exactly as it did before. A crash is the harder half. Everything
-- written after the last checkpoint exists only in the WAL: each page change an
-- insert or a vacuum makes is its own generic-WAL record (docs/STORAGE.md §9),
-- and recovery has to rebuild the pages from them. An insert path that changed
-- pages without logging them passes the restart half and fails here, because
-- the rows it added are simply not on disk when the server comes back.
--
-- The comparisons are exact — the same ids in the same order — because nothing
-- changes the index between the snapshot and the check.

CREATE TABLE rs (id int, bucket int, embedding real[]);
ALTER TABLE rs SET (autovacuum_enabled = off);
INSERT INTO rs
SELECT i, i % 10,
       ARRAY[(i % 17)::real, ((i * 7) % 13)::real, ((i * 3) % 11)::real, (i % 5)::real]
FROM generate_series(1, 400) i;
INSERT INTO rs VALUES (901, 7, NULL);
CREATE INDEX rs_idx ON rs USING brindle (embedding, bucket);

-- The top 10 for a fixed set of queries, through the index. Rows from 1000 up
-- sit far from the fixture, at [id, id + 1, 0, 0], so their own vector finds
-- them first.
CREATE FUNCTION answers() RETURNS TABLE (q int, ids int[])
LANGUAGE sql SET enable_seqscan = off AS $$
    SELECT q.q, (SELECT array_agg(id)
                 FROM (SELECT id FROM rs ORDER BY embedding <-> q.v LIMIT 10) s)
    FROM (VALUES (1, ARRAY[1, 2, 3, 4]::real[]),
                 (2, ARRAY[16, 0, 10, 0.5]::real[]),
                 (3, ARRAY[8, 6.5, 5, 2]::real[]),
                 (4, ARRAY[1010, 1011, 0, 0]::real[]),
                 (5, ARRAY[2010, 2011, 0, 0]::real[]),
                 (6, ARRAY[2001, 2002, 0, 0]::real[])) q (q, v)
$$;

DO $$
DECLARE line text; plan text := '';
BEGIN
    SET LOCAL enable_seqscan = off;
    FOR line IN EXECUTE
        'EXPLAIN SELECT id FROM rs ORDER BY embedding <-> ARRAY[1,2,3,4]::real[] LIMIT 10'
    LOOP
        plan := plan || line || E'\n';
    END LOOP;
    IF plan NOT LIKE '%Index Scan using rs_idx%' THEN
        RAISE EXCEPTION 'the queries do not use the index, so this proves nothing:%',
            E'\n' || plan;
    END IF;
END $$;

-- Writes after the build: inserts, deletes and the vacuum that tombstones them.
INSERT INTO rs SELECT i, i % 10, ARRAY[i::real, (i + 1)::real, 0, 0]
FROM generate_series(1000, 1019) i;
DELETE FROM rs WHERE id BETWEEN 1000 AND 1004;
VACUUM rs;

CREATE TABLE before_restart AS SELECT * FROM answers();
DO $$
BEGIN
    IF (SELECT ids[1] FROM before_restart WHERE q = 4) IS DISTINCT FROM 1010 THEN
        RAISE EXCEPTION 'precondition: row 1010 is not its own nearest neighbour: %',
            (SELECT ids FROM before_restart WHERE q = 4);
    END IF;
END $$;

-- brindle:restart

DO $$
DECLARE diff text;
BEGIN
    SELECT string_agg(format('query %s: %s before, %s after', b.q, b.ids, a.ids), '; ')
    INTO diff
    FROM before_restart b JOIN answers() a USING (q)
    WHERE a.ids IS DISTINCT FROM b.ids;
    IF diff IS NOT NULL THEN
        RAISE EXCEPTION 'a clean restart changed what the index answers: %', diff;
    END IF;
END $$;

-- From here on, everything the index learns exists only in the WAL until the
-- next checkpoint, which the crash below arrives before.
CHECKPOINT;
INSERT INTO rs SELECT i, i % 10, ARRAY[i::real, (i + 1)::real, 0, 0]
FROM generate_series(2000, 2019) i;
INSERT INTO rs VALUES (902, 7, NULL);
DELETE FROM rs WHERE id BETWEEN 2000 AND 2002;
VACUUM rs;

CREATE TABLE before_crash AS SELECT * FROM answers();
DO $$
BEGIN
    IF (SELECT ids[1] FROM before_crash WHERE q = 5) IS DISTINCT FROM 2010 THEN
        RAISE EXCEPTION 'precondition: row 2010 is not its own nearest neighbour: %',
            (SELECT ids FROM before_crash WHERE q = 5);
    END IF;
END $$;

-- brindle:crash

DO $$
DECLARE diff text;
BEGIN
    SELECT string_agg(format('query %s: %s before, %s after', b.q, b.ids, a.ids), '; ')
    INTO diff
    FROM before_crash b JOIN answers() a USING (q)
    WHERE a.ids IS DISTINCT FROM b.ids;
    IF diff IS NOT NULL THEN
        RAISE EXCEPTION 'crash recovery changed what the index answers: %', diff;
    END IF;
END $$;

-- Every surviving row with a vector is still reachable through the index, not
-- just the ones the fixed queries happen to land on.
DO $$
DECLARE missing int[];
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT array_agg(r.id ORDER BY r.id) INTO missing
    FROM rs r
    WHERE r.id >= 1000
      AND (SELECT s.id FROM rs s ORDER BY s.embedding <-> r.embedding LIMIT 1) IS DISTINCT FROM r.id;
    IF missing IS NOT NULL THEN
        RAISE EXCEPTION 'rows not found by their own vector after recovery: %', missing;
    END IF;
END $$;

-- And the recovered index takes new writes.
INSERT INTO rs VALUES (3000, 0, ARRAY[3000, 3001, 0, 0]::real[]);
DO $$
DECLARE nearest int;
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT id INTO nearest FROM rs ORDER BY embedding <-> ARRAY[3000, 3001, 0, 0]::real[] LIMIT 1;
    IF nearest IS DISTINCT FROM 3000 THEN
        RAISE EXCEPTION 'an insert after recovery is not found: nearest is %', nearest;
    END IF;
END $$;
