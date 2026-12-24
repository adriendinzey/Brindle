#!/usr/bin/env python3
"""Turn a TEXMEX vector file into rows Postgres can COPY.

    python3 benches/ann/fvecs.py vectors <file.fvecs> [limit]   # id <tab> [c,c,...]
    python3 benches/ann/fvecs.py truth   <file.ivecs> [limit]   # id <tab> {n,n,...}

An `.fvecs` file is records of a little-endian int32 dimension followed by that
many float32s; `.ivecs` holds int32s instead. Ids are 0-based, as the
ground-truth files name them. Standard library only, like the rest of `benches/`.
"""

import sys
from array import array


def records(path, typecode, limit):
    with open(path, "rb") as fh:
        n = 0
        while limit is None or n < limit:
            head = fh.read(4)
            if not head:
                return
            dim = int.from_bytes(head, "little")
            body = fh.read(4 * dim)
            if dim <= 0 or len(body) != 4 * dim:
                raise SystemExit(f"{path}: record {n} is damaged (dimension {dim})")
            values = array(typecode, body)
            if sys.byteorder != "little":
                values.byteswap()
            yield n, values
            n += 1


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("vectors", "truth"):
        raise SystemExit(__doc__)
    kind, path = sys.argv[1:3]
    limit = int(sys.argv[3]) if len(sys.argv) == 4 else None
    typecode, opening, closing = ("f", "[", "]") if kind == "vectors" else ("i", "{", "}")
    out = sys.stdout
    for n, values in records(path, typecode, limit):
        out.write(f"{n}\t{opening}{','.join(map(repr, values))}{closing}\n")


if __name__ == "__main__":
    main()
