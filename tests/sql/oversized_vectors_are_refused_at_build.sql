-- A vector too wide for the index must be refused when it goes in.
--
-- Every element tuple has to fit one index page (docs/STORAGE.md §5), which
-- caps an indexed vector at 2000 dimensions — fewer with attribute columns. The
-- `brindle_vector` type and `real[]` both hold wider values than that, so the
-- refusal has to happen at the index's door: at CREATE INDEX for rows already
-- there, and at INSERT for rows that arrive later. An index that accepted a
-- wider vector would have nowhere to put it.
--
-- The real[] opclass is the path that mattered historically: brindle_vector
-- validates its own input, real[] did not.

CREATE TABLE wide (id int, embedding real[]);

DO $$
DECLARE ok bool := false;
BEGIN
    INSERT INTO wide
    SELECT 1, (SELECT array_agg(1.0::real) FROM generate_series(1, 2001));
    BEGIN
        CREATE INDEX wide_idx ON wide USING brindle (embedding);
    EXCEPTION WHEN OTHERS THEN
        ok := true;
        IF SQLERRM NOT LIKE '%2001%' OR SQLERRM NOT LIKE '%2000%' THEN
            RAISE EXCEPTION
                'refused, but the message names neither the width nor the limit: %',
                SQLERRM;
        END IF;
    END;
    IF NOT ok THEN
        RAISE EXCEPTION
            'CREATE INDEX accepted a 2001-dimension vector, which no index page holds';
    END IF;
END $$;

-- The limit itself must still work.
DELETE FROM wide;
INSERT INTO wide
SELECT 1, (SELECT array_agg(1.0::real) FROM generate_series(1, 2000));
CREATE INDEX wide_idx ON wide USING brindle (embedding);

DO $$
DECLARE found int;
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT id INTO found FROM wide
    ORDER BY embedding <-> (SELECT array_agg(1.0::real)::real[] FROM generate_series(1, 2000))
    LIMIT 1;
    IF found <> 1 THEN
        RAISE EXCEPTION 'an index at exactly the limit did not answer, got %', found;
    END IF;
END $$;

-- An insert past the limit into the existing index is refused the same way,
-- and leaves the index as it was.
DO $$
DECLARE ok bool := false;
BEGIN
    BEGIN
        INSERT INTO wide
        SELECT 3, (SELECT array_agg(3.0::real) FROM generate_series(1, 2001));
    EXCEPTION WHEN OTHERS THEN
        ok := true;
        IF SQLERRM NOT LIKE '%2001%' OR SQLERRM NOT LIKE '%2000%' THEN
            RAISE EXCEPTION
                'refused, but the message names neither the width nor the limit: %',
                SQLERRM;
        END IF;
    END;
    IF NOT ok THEN
        RAISE EXCEPTION 'INSERT accepted a 2001-dimension vector into the index';
    END IF;
END $$;

-- Insert and vacuum at the limit: the write paths, not only the build, must
-- handle a tuple that fills most of a page.
INSERT INTO wide
SELECT 2, (SELECT array_agg(2.0::real) FROM generate_series(1, 2000));
DELETE FROM wide WHERE id = 2;
VACUUM wide;

DO $$
DECLARE found int;
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT id INTO found FROM wide
    ORDER BY embedding <-> (SELECT array_agg(1.0::real)::real[] FROM generate_series(1, 2000))
    LIMIT 1;
    IF found <> 1 THEN
        RAISE EXCEPTION 'an index at the limit stopped answering after insert and vacuum, got %', found;
    END IF;
END $$;

-- Attribute columns share the page with the vector, and the size is checked at
-- a tall level rather than the one a row draws. Eight attributes at 2000
-- dimensions fit a level-0 node exactly but no taller one, so accepting the
-- width would fail about one insert in m, at random. It is refused outright,
-- every time; 1968 dimensions — 32 fewer, the room eight attributes take — are
-- accepted, and every row goes in.
CREATE TABLE wide_attrs (id int, embedding real[],
    a1 int, a2 int, a3 int, a4 int, a5 int, a6 int, a7 int, a8 int);
CREATE INDEX wide_attrs_idx ON wide_attrs
    USING brindle (embedding, a1, a2, a3, a4, a5, a6, a7, a8);

DO $$
DECLARE ok bool := false;
BEGIN
    BEGIN
        INSERT INTO wide_attrs
        SELECT 1, (SELECT array_agg(1.0::real) FROM generate_series(1, 2000)),
               1, 2, 3, 4, 5, 6, 7, 8;
    EXCEPTION WHEN OTHERS THEN
        ok := true;
        IF SQLERRM NOT LIKE '%2000%' OR SQLERRM NOT LIKE '%attribute%' THEN
            RAISE EXCEPTION
                'refused, but the message names neither the width nor the attributes: %',
                SQLERRM;
        END IF;
    END;
    IF NOT ok THEN
        RAISE EXCEPTION
            'INSERT accepted 2000 dimensions with eight attributes, which fits only a level-0 node';
    END IF;
END $$;

-- 200 rows: with the default m = 16, about a dozen draw a level above 0. Each
-- row gets its own vector, so the check below can name a missing one.
INSERT INTO wide_attrs
SELECT i, (SELECT array_agg(CASE WHEN d = 1 THEN i::real ELSE 0 END)
           FROM generate_series(1, 1968) d),
       i, i, i, i, i, i, i, i
FROM generate_series(1, 200) i;

DO $$
DECLARE missing int[];
BEGIN
    SET LOCAL enable_seqscan = off;
    SELECT array_agg(w.id ORDER BY w.id) INTO missing FROM wide_attrs w
    WHERE (SELECT s.id FROM wide_attrs s ORDER BY s.embedding <-> w.embedding LIMIT 1)
          IS DISTINCT FROM w.id;
    IF missing IS NOT NULL THEN
        RAISE EXCEPTION 'rows at 1968 dimensions with eight attributes are not findable: %', missing;
    END IF;
END $$;
