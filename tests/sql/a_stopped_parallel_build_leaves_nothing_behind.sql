-- A parallel build that is cancelled, or that meets a bad row, must leave the
-- session as it was: no thread still running, no signal still blocked, and an index
-- that builds the next time.
--
-- A second session watches this one's threads in /proc and cancels the build once
-- there is more than one, so the cancel always lands while helpers are at work, and
-- a build that never started any fails here. Without a /proc there is nothing to
-- watch, and only the bad row and the rebuild are checked.

CREATE EXTENSION IF NOT EXISTS dblink;

SET max_parallel_maintenance_workers = 3;
SET max_parallel_workers = 8;

CREATE FUNCTION threads(pid text) RETURNS bigint LANGUAGE sql VOLATILE AS $$
    SELECT count(*) FROM pg_ls_dir('/proc/' || pid || '/task', true, false)
$$;
SELECT threads('self') > 0 AS has_proc \gset

CREATE TABLE stopped (id int, embedding real[]);
INSERT INTO stopped
SELECT i, (SELECT array_agg((hashint4(i * 16 + d) % 1000)::real) FROM generate_series(1, 16) d)
FROM generate_series(1, 3000) i;

\if :has_proc
SELECT dblink_connect('watcher',
    'dbname=' || current_database() ||
    ' port=' || current_setting('port') ||
    ' host=' || (string_to_array(current_setting('unix_socket_directories'), ',')) [1])
\g /dev/null
SELECT dblink_send_query('watcher', format($watch$
    DO $body$
    BEGIN
        FOR tries IN 1..30000 LOOP
            IF threads('%1$s') > 1 THEN
                PERFORM pg_cancel_backend(%1$s);
                RETURN;
            END IF;
            PERFORM pg_sleep(0.002);
        END LOOP;
    END $body$
$watch$, pg_backend_pid()))
\g /dev/null

DO $$
DECLARE cancelled bool := false;
BEGIN
    BEGIN
        CREATE INDEX stopped_idx ON stopped USING brindle (embedding);
    EXCEPTION WHEN query_canceled THEN
        cancelled := true;
    END;
    IF NOT cancelled THEN
        RAISE EXCEPTION 'the build ran to its end: it started no threads, or ignored the cancel';
    END IF;
    IF threads('self') <> 1 THEN
        RAISE EXCEPTION 'a cancelled build left % threads', threads('self');
    END IF;
END $$;
SELECT dblink_disconnect('watcher')
\g /dev/null
\endif

-- A row the index refuses, after the first batch.
INSERT INTO stopped VALUES (3001, '{1,2,3}');
DO $$
DECLARE refused bool := false;
BEGIN
    BEGIN
        CREATE INDEX stopped_idx ON stopped USING brindle (embedding);
    EXCEPTION WHEN OTHERS THEN
        refused := SQLERRM LIKE '%dimension mismatch%';
    END;
    IF NOT refused THEN
        RAISE EXCEPTION 'the bad row did not fail the build as expected';
    END IF;
    IF threads('self') > 1 THEN
        RAISE EXCEPTION 'a failed build left % threads', threads('self');
    END IF;
END $$;

DELETE FROM stopped WHERE id = 3001;
CREATE INDEX stopped_idx ON stopped USING brindle (embedding);

DO $$
DECLARE missed int;
BEGIN
    IF threads('self') > 1 THEN
        RAISE EXCEPTION 'a finished build left % threads', threads('self');
    END IF;
    SET LOCAL enable_seqscan = off;
    SELECT count(*) INTO missed FROM stopped s
    WHERE s.id % 30 = 0
      AND (SELECT n.id FROM stopped n ORDER BY n.embedding <-> s.embedding LIMIT 1) <> s.id;
    IF missed > 0 THEN
        RAISE EXCEPTION '% of 100 rows are not their own nearest neighbor', missed;
    END IF;
END $$;

-- A timeout arrives as a signal. One still blocked by the build never would.
SET statement_timeout = '100ms';
DO $$
DECLARE timed_out bool := false;
BEGIN
    BEGIN
        PERFORM pg_sleep(5);
    EXCEPTION WHEN query_canceled THEN
        timed_out := true;
    END;
    IF NOT timed_out THEN
        RAISE EXCEPTION 'signals no longer reach this session after a parallel build';
    END IF;
END $$;
