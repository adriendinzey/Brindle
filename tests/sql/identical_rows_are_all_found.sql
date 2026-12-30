-- Rows with equal vectors must all be found, and must not hide the others.
--
-- Boilerplate text, default values and a document loaded twice all give rows with the
-- same vector. Equal vectors are each other's nearest neighbors, so they used to fill
-- each other's neighbor lists with the oldest of them. Nothing led to the newer ones,
-- and nothing led out: a search that met them returned forty or so of them, whatever
-- `ef_search` was, and never the rows it was after.
--
-- Both ways into the index are covered, because they are different code: the build, and
-- an INSERT into the finished index.

SELECT setseed(0.125);
CREATE TABLE twins (id int, tenant int, embedding real[]);
ALTER TABLE twins SET (autovacuum_enabled = off);

-- Every fifth row is the same one.
INSERT INTO twins
SELECT i, i % 7,
       CASE WHEN i % 5 = 0 THEN ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[]
            ELSE (SELECT array_agg(random()::real) FROM generate_series(1, 8) d WHERE i > 0)
       END
FROM generate_series(1, 3000) i;
CREATE INDEX twins_idx ON twins USING brindle (embedding, tenant);

-- Then more of it, and more ordinary rows, one INSERT at a time as far as the index can tell.
INSERT INTO twins
SELECT i, i % 7,
       CASE WHEN i % 2 = 0 THEN ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[]
            ELSE (SELECT array_agg(random()::real) FROM generate_series(1, 8) d WHERE i > 0)
       END
FROM generate_series(3001, 3400) i;

SET enable_seqscan = off;
SET brindle.ef_search = 1000;

DO $$
DECLARE plan text; line text; got bigint; want bigint;
BEGIN
    plan := '';
    FOR line IN EXPLAIN SELECT id FROM twins
        ORDER BY embedding <-> ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[] LIMIT 800
    LOOP plan := plan || line; END LOOP;
    IF plan NOT LIKE '%Index Scan using twins_idx%' THEN
        RAISE EXCEPTION 'fixture is not testing the index: %', plan;
    END IF;

    -- 600 from the build and 200 inserted since.
    SELECT count(*) FILTER (WHERE id % 5 = 0 AND id <= 3000 OR id % 2 = 0 AND id > 3000)
    INTO got FROM (
        SELECT id FROM twins
        ORDER BY embedding <-> ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[] LIMIT 800
    ) nearest;
    IF got <> 800 THEN
        RAISE EXCEPTION 'found % of 800 identical rows', got;
    END IF;

    -- The same under a filter, where the copies in between do not match.
    SELECT count(*) INTO want FROM twins
    WHERE tenant = 3 AND (id % 5 = 0 AND id <= 3000 OR id % 2 = 0 AND id > 3000);
    SELECT count(*) FILTER (WHERE embedding = ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[])
    INTO got FROM (
        SELECT embedding FROM twins WHERE tenant = 3
        ORDER BY embedding <-> ARRAY[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]::real[] LIMIT 300
    ) nearest;
    IF want < 100 OR got <> want THEN
        RAISE EXCEPTION 'found % of % identical rows of one tenant', got, want;
    END IF;
END $$;

-- Each other row is its own nearest neighbor, at the default setting.
RESET brindle.ef_search;
DO $$
DECLARE r record; nearest int; missed int := 0; tried int := 0;
BEGIN
    FOR r IN SELECT id, embedding FROM twins
             WHERE id % 5 <> 0 AND id <= 3000 AND id % 9 = 0 OR id % 2 = 1 AND id > 3000
    LOOP
        SELECT id INTO nearest FROM twins ORDER BY embedding <-> r.embedding LIMIT 1;
        tried := tried + 1;
        IF nearest IS DISTINCT FROM r.id THEN missed := missed + 1; END IF;
    END LOOP;
    IF tried < 400 OR missed > 2 THEN
        RAISE EXCEPTION '% of % rows did not find themselves', missed, tried;
    END IF;
END $$;
