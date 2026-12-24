-- An index with an attribute column keeps each neighbor's value in the neighbor
-- lists, so a filtered search decides on a copy. Take the copies through the
-- things that could part them from the rows: a vacuum whose freed slots are
-- reused by rows with other values, inserts that rewrite full lists, and a crash
-- replayed from WAL.
--
-- Filtered answers are compared with an exact ranking the index cannot provide.
-- The table is small and ef_search large, so the search is exhaustive and any
-- difference is a wrong value, not a missed neighbor.

CREATE TABLE attr_copy (id int, embedding real[], bucket int);
ALTER TABLE attr_copy SET (autovacuum_enabled = off);

INSERT INTO attr_copy
SELECT i, ARRAY[(i * 37 % 1009)::real, (i * 91 % 1013)::real], i % 10
FROM generate_series(1, 600) i;
CREATE INDEX attr_copy_idx ON attr_copy USING brindle (embedding, bucket);

-- An unlogged index is reset from its init fork by the crash below, and then
-- has to grow again from the layout recorded there.
CREATE UNLOGGED TABLE attr_unlogged (id int, embedding real[], bucket int);
CREATE INDEX attr_unlogged_idx ON attr_unlogged USING brindle (embedding, bucket);
INSERT INTO attr_unlogged SELECT * FROM attr_copy;

CREATE FUNCTION assert_filtered_matches_exact(tab regclass, stage text) RETURNS void
LANGUAGE plpgsql AS $$
DECLARE
    b int;
    got int[];
    want int[];
    line text;
    pushed bool := false;
BEGIN
    SET LOCAL enable_seqscan = off;
    SET LOCAL brindle.ef_search = 2000;
    FOR line IN EXECUTE format(
        'EXPLAIN (COSTS OFF) SELECT id FROM %s WHERE bucket = 3
         ORDER BY embedding <-> ARRAY[500, 500]::real[] LIMIT 15', tab)
    LOOP
        pushed := pushed OR line LIKE '%Index Cond: (bucket = 3)%';
    END LOOP;
    IF NOT pushed THEN
        RAISE EXCEPTION '%: the filter is not being answered by the index', stage;
    END IF;

    FOR b IN 0..9 LOOP
        EXECUTE format(
            'SELECT array_agg(id ORDER BY id) FROM (
                 SELECT id FROM %s WHERE bucket = %s
                 ORDER BY embedding <-> ARRAY[500, 500]::real[] LIMIT 15) s', tab, b) INTO got;
        EXECUTE format(
            'SELECT array_agg(id ORDER BY id) FROM (
                 SELECT id FROM %s WHERE bucket = %s
                 ORDER BY brindle_l2_distance(embedding, ARRAY[500, 500]::real[]) LIMIT 15) s',
            tab, b) INTO want;
        IF got IS DISTINCT FROM want THEN
            RAISE EXCEPTION '%: bucket % returned %, expected %', stage, b, got, want;
        END IF;
    END LOOP;
END $$;

SELECT assert_filtered_matches_exact('attr_copy', 'after the build');

DELETE FROM attr_copy WHERE id <= 200;
VACUUM attr_copy;
-- The freed heap slots come back holding rows of other buckets.
INSERT INTO attr_copy
SELECT i, ARRAY[(i * 37 % 1009)::real, (i * 91 % 1013)::real], (i + 5) % 10
FROM generate_series(1001, 1300) i;
SELECT assert_filtered_matches_exact('attr_copy', 'after vacuum and reuse');
SELECT assert_filtered_matches_exact('attr_unlogged', 'unlogged, before the crash');

-- brindle:crash

SELECT assert_filtered_matches_exact('attr_copy', 'after the crash');
INSERT INTO attr_copy
SELECT i, ARRAY[(i * 37 % 1009)::real, (i * 91 % 1013)::real], i % 10
FROM generate_series(2001, 2100) i;
SELECT assert_filtered_matches_exact('attr_copy', 'inserts after the crash');

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM attr_unlogged) THEN
        RAISE EXCEPTION 'the crash did not reset the unlogged table, so this tests nothing';
    END IF;
END $$;
INSERT INTO attr_unlogged SELECT * FROM attr_copy;
SELECT assert_filtered_matches_exact('attr_unlogged', 'unlogged, refilled after the crash');
