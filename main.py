"""Fastest maze shortest-path solver.

Two exact strategies, chosen per maze:

1. Monotone shortcut (large, not-too-dense mazes): if a path from S to E
   exists that only moves toward E (row step toward E's row, column step
   toward E's column), its length is the Manhattan distance, which no path
   can beat.  Reachability under monotone moves is computed row by row
   with Python integers as bitsets: one bit per column between S and E,
   vertical moves are a bitwise AND with the next row's open cells, and
   horizontal propagation inside a row uses binary doubling (propagate
   1, 2, 4, ... cells at a time, with masks of consecutive open cells).
   This settles open grids, sparse random walls and pillar lattices in
   a few milliseconds regardless of their area.

2. Bidirectional breadth-first search (everything else): expand the
   smaller frontier one level at a time from both S and E over a flat
   byte grid padded with a wall row above and below (the newline column
   is translated to wall, so left/right moves cannot wrap).  Open cells
   are byte 0, walls and settled cells byte 1, and the two live
   frontiers bytes 2 and 3; a frontier cell is demoted to 1 as it is
   expanded, so meeting the other side's live frontier gives the exact
   distance: the new level of this side plus the other side's level.
   If either frontier empties, E is unreachable and the answer is -1.

Input: the single file in $MAKEFUN_INPUT_DIR (default /input), holding
one or more mazes separated by one empty line.  Output: one answer per
maze, in order, to the matching .out file in $MAKEFUN_OUTPUT_DIR
(default /output).
"""

import os

# Byte translation tables, built once.
# _GRID: '.' -> 0 (open); everything else ('#', newline, 'S', 'E') -> 1.
_GRID = bytearray(b"\x01" * 256)
_GRID[46] = 0
_GRID = bytes(_GRID)
# _BITS: '.', 'S', 'E' -> '1'; everything else -> '0', for int(..., 2).
_BITS = bytearray(b"0" * 256)
for _c in b".SE":
    _BITS[_c] = 49
_BITS = bytes(_BITS)


def _monotone(block, stride, s, e):
    """True if a toward-E-only path from S to E exists in this maze."""
    sy, sx = divmod(s, stride)
    ey, ex = divmod(e, stride)
    lo = sx if sx < ex else ex
    hi = ex if sx < ex else sx
    width = hi - lo + 1
    reach = None
    y = sy
    step = 1 if ey > sy else -1
    while True:
        seg = block[y * stride + lo:y * stride + hi + 1]
        open_row = int(seg.translate(_BITS), 2)
        if reach is None:
            reach = (1 << (hi - sx)) & open_row
        else:
            reach &= open_row
        if not reach:
            return False
        if ex > sx:
            # Moving right is a shift toward the low bit (column hi).
            mask = open_row
            k = 1
            while k <= width:
                reach |= (reach >> k) & mask
                mask &= mask >> k
                k <<= 1
        elif ex < sx:
            mask = open_row
            k = 1
            while k <= width:
                reach |= (reach << k) & mask
                mask &= mask << k
                k <<= 1
        if y == ey:
            return bool(reach >> (hi - ex) & 1)
        y += step


def _bidirectional(block, stride, s, e):
    """Exact shortest path by level-by-level search from both ends."""
    pad = b"\x01" * stride
    g = bytearray(pad)
    g += block.translate(_GRID)
    g += pad
    start = s + stride
    goal = e + stride
    g[start] = 2
    g[goal] = 3
    front_a = [start]
    front_b = [goal]
    dist_a = 0
    dist_b = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            dist_a += 1
            nxt = []
            append = nxt.append
            for cell in front_a:
                g[cell] = 1
                n = cell - 1
                c = g[n]
                if not c:
                    g[n] = 2
                    append(n)
                elif c == 3:
                    return dist_a + dist_b
                n = cell + 1
                c = g[n]
                if not c:
                    g[n] = 2
                    append(n)
                elif c == 3:
                    return dist_a + dist_b
                n = cell - stride
                c = g[n]
                if not c:
                    g[n] = 2
                    append(n)
                elif c == 3:
                    return dist_a + dist_b
                n = cell + stride
                c = g[n]
                if not c:
                    g[n] = 2
                    append(n)
                elif c == 3:
                    return dist_a + dist_b
            front_a = nxt
        else:
            dist_b += 1
            nxt = []
            append = nxt.append
            for cell in front_b:
                g[cell] = 1
                n = cell - 1
                c = g[n]
                if not c:
                    g[n] = 3
                    append(n)
                elif c == 2:
                    return dist_a + dist_b
                n = cell + 1
                c = g[n]
                if not c:
                    g[n] = 3
                    append(n)
                elif c == 2:
                    return dist_a + dist_b
                n = cell - stride
                c = g[n]
                if not c:
                    g[n] = 3
                    append(n)
                elif c == 2:
                    return dist_a + dist_b
                n = cell + stride
                c = g[n]
                if not c:
                    g[n] = 3
                    append(n)
                elif c == 2:
                    return dist_a + dist_b
            front_b = nxt
    return -1


def solve(block):
    """Shortest S-to-E path length in one maze block, or -1."""
    nl = block.find(b"\n")
    width = len(block) if nl < 0 else nl
    stride = width + 1
    s = block.find(b"S")
    e = block.find(b"E")
    # The monotone test costs a few milliseconds on a large maze and
    # settles the open kinds outright; dense mazes (perfect mazes,
    # serpentines, wall fields) go straight to the search.
    size = len(block)
    if size > 4000 and block.count(35) * 100 < size * 42:
        if _monotone(block, stride, s, e):
            sy, sx = divmod(s, stride)
            ey, ex = divmod(e, stride)
            return abs(ey - sy) + abs(ex - sx)
    return _bidirectional(block, stride, s, e)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [str(solve(block)) for block in data.split(b"\n\n") if block.strip()]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers))
        fh.write("\n")


if __name__ == "__main__":
    main()
