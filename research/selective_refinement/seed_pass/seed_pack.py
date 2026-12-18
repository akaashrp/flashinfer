import triton as tr
import triton.language as tl


@tr.jit
def pack_nominees(
    TILES,
    OFFSETS,
    MAP,
    WORK,
    COUNT,
    REAL,
    ERR,
    V: tl.constexpr,
    NV: tl.constexpr,
    NVP: tl.constexpr,
    TILE: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    PICKS: tl.constexpr,
):
    group = tl.program_id(1)
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = group * Q + slot // (K * PICKS)
    live = q < tl.load(REAL)
    chosen = tl.load(TILES + q * K + (slot // PICKS) % K, live, -1).to(tl.int32)
    tile_ok = (chosen >= 0) & (chosen < NV)
    offset = tl.load(
        OFFSETS + (q * NVP + chosen) * PICKS + slot % PICKS, live & tile_ok, TILE
    ).to(tl.int32)
    token = chosen * TILE + offset
    valid = live & tile_ok & (offset < TILE) & (token < V)
    if tl.sum((live & ~valid).to(tl.int32), 0) != 0:
        tl.atomic_or(ERR, 4, sem="relaxed")

    bit = tl.full((BLOCK,), 1, tl.uint32) << (token % 32).to(tl.uint32)
    previous = tl.atomic_or(
        MAP + group * (V // 32) + token // 32, bit, valid, sem="relaxed"
    )
    winner = valid & ((previous & bit) == 0)
    local = tl.cumsum(winner.to(tl.int32), 0) - 1
    base = tl.atomic_add(COUNT + group, tl.sum(winner.to(tl.int32), 0), sem="relaxed")
    tl.store(WORK + group * V + base + local, token, winner)


@tr.jit
def append_residual(
    UPPER,
    FLOOR,
    MAP,
    WORK,
    SEEDS,
    RESIDUAL,
    REAL,
    V: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    Q: tl.constexpr,
    GROUPS: tl.constexpr,
):
    vi = tl.program_id(0) * R + tl.arange(0, R)
    real = tl.load(REAL)
    for group in tl.static_range(GROUPS):
        q = group * Q + tl.arange(0, Q)
        live = q < real
        hi = tl.load(
            UPPER + vi[:, None] * M + q[None, :],
            (vi < V)[:, None] & live[None, :],
            -float("inf"),
        ).to(tl.float32)
        floor = tl.load(FLOOR + q, live, float("inf"))
        eligible = tl.sum((hi >= floor[None, :]).to(tl.int32), 1) > 0
        word = tl.load(MAP + group * (V // 32) + vi // 32, vi < V, 0)
        seeded = ((word >> (vi % 32).to(tl.uint32)) & 1) != 0
        keep = (vi < V) & eligible & ~seeded
        local = tl.cumsum(keep.to(tl.int32), 0) - 1
        base = tl.atomic_add(
            RESIDUAL + group, tl.sum(keep.to(tl.int32), 0), sem="relaxed"
        )
        seeds = tl.load(SEEDS + group)
        tl.store(WORK + group * V + seeds + base + local, vi, keep)
