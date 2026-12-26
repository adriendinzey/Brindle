-- 0.3.0 adds filters on dates, timestamps, text, uuid and enums. The same classes
-- are created for a new installation by src/index_am/attrs.rs.
CREATE OPERATOR CLASS brindle_date_ops DEFAULT FOR TYPE date USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_timestamp_ops DEFAULT FOR TYPE timestamp USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_timestamptz_ops DEFAULT FOR TYPE timestamptz USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_text_ops DEFAULT FOR TYPE text USING brindle AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS brindle_uuid_ops DEFAULT FOR TYPE uuid USING brindle AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS brindle_enum_ops DEFAULT FOR TYPE anyenum USING brindle AS
    OPERATOR 3 =;
