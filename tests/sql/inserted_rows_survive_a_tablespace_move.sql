-- A transaction that has inserted rows and then moves the index must still see
-- them, and so must everyone after it commits.
--
-- `ALTER INDEX ... SET TABLESPACE` copies the index to a new relfilenumber while
-- keeping its oid. The rows this transaction inserted are on pages that may
-- still be dirty in the buffer cache when the copy is taken; they have to come
-- across with it, and inserts made after the move have to land in the new file.

CREATE TABLE mv (id int, embedding real[]);
ALTER TABLE mv SET (autovacuum_enabled = off);
INSERT INTO mv SELECT i, ARRAY[i::real, (i + 1)::real] FROM generate_series(1, 300) i;
CREATE INDEX mv_idx ON mv USING brindle (embedding);

-- The harness makes an empty directory per case; the drop first because a
-- tablespace is cluster-wide and a case that failed before its own cleanup
-- leaves the catalog entry for the next run.
DROP TABLESPACE IF EXISTS brindle_visible_ts;
CREATE TABLESPACE brindle_visible_ts LOCATION :'tablespace_dir';

-- No scan between the insert and the move, so the move copies pages that only
-- the insert has touched.
BEGIN;
SET LOCAL enable_seqscan = off;
INSERT INTO mv VALUES (9101, ARRAY[9101.0::real, 9102.0::real]);
ALTER INDEX mv_idx SET TABLESPACE brindle_visible_ts;

-- Insert a second row after the move as well: the first exercises a row carried
-- across by the copy, the second an insert into the moved index.
INSERT INTO mv VALUES (9103, ARRAY[9103.0::real, 9104.0::real]);

SELECT id AS after_move FROM mv
ORDER BY embedding <-> ARRAY[9101.0, 9102.0]::real[] LIMIT 1 \gset
SELECT id AS second_inserted FROM mv
ORDER BY embedding <-> ARRAY[9103.0, 9104.0]::real[] LIMIT 1 \gset
SELECT set_config('brindle_test.after_move', :'after_move', true) \gset carry_
SELECT set_config('brindle_test.second_inserted', :'second_inserted', true) \gset carry_

DO $$
DECLARE
    after_move    int := current_setting('brindle_test.after_move')::int;
    second_inserted int := current_setting('brindle_test.second_inserted')::int;
BEGIN
    IF after_move IS DISTINCT FROM 9101 THEN
        RAISE EXCEPTION
            'a row inserted before a tablespace move went invisible to its own '
            'transaction after it: nearest to [9101,9102] is %', after_move;
    END IF;
    IF second_inserted IS DISTINCT FROM 9103 THEN
        RAISE EXCEPTION
            'a row inserted after a tablespace move is not visible to its own '
            'transaction: nearest to [9103,9104] is %', second_inserted;
    END IF;
END $$;

COMMIT;

-- Both rows must be in the committed index, on the new tablespace.
DO $$
DECLARE first_id int; second_id int;
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT id INTO first_id FROM mv
    ORDER BY embedding <-> ARRAY[9101.0, 9102.0]::real[] LIMIT 1;
    SELECT id INTO second_id FROM mv
    ORDER BY embedding <-> ARRAY[9103.0, 9104.0]::real[] LIMIT 1;
    IF first_id IS DISTINCT FROM 9101 OR second_id IS DISTINCT FROM 9103 THEN
        RAISE EXCEPTION
            'rows inserted around a tablespace move are missing from the committed '
            'index: got % and %, expected 9101 and 9103', first_id, second_id;
    END IF;
END $$;

ALTER INDEX mv_idx SET TABLESPACE pg_default;
DROP TABLE mv;
DROP TABLESPACE IF EXISTS brindle_visible_ts;
