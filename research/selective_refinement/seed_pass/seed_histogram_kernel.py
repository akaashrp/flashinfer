import triton
import triton.language as tl


@triton.jit
def seed_histogram_floor(
    scored_seeds,
    seed_counts,
    tile_witnesses,
    live_rows,
    out,
    score_stride: tl.constexpr,
    query_group: tl.constexpr,
    k: tl.constexpr,
    score_block: tl.constexpr,
    bins: tl.constexpr,
    scale: tl.constexpr,
):
    query = tl.program_id(0)
    live = tl.load(live_rows)
    if query < live:
        count = tl.load(seed_counts + query // query_group)
        witness = tl.load(tile_witnesses + query * k + tl.arange(0, k)).to(tl.float32)
        anchor = tl.min(witness, axis=0)
        column = tl.arange(0, score_block)
        score = tl.load(
            scored_seeds + query * score_stride + column,
            mask=column < count,
            other=0.0,
        ).to(tl.float32)

        # The anchor already certifies k candidates. Only positive bins can
        finite = (score == score) & (tl.abs(score) != float("inf"))
        delta = tl.inline_asm_elementwise(
            "sub.rm.f32 $0, $1, $2;",
            "=f,f,f",
            [score, anchor],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        coordinate = tl.where(finite, delta * scale, 0.0)
        bucket = tl.minimum(tl.maximum(coordinate, 0.0), bins - 1).to(tl.int32)
        counts = tl.histogram(bucket, bins, mask=(column < count) & (bucket > 0))
        suffix = tl.sum(counts, axis=0) - tl.cumsum(counts, axis=0) + counts
        highest = tl.max(tl.where(suffix >= k, tl.arange(0, bins), 0), axis=0)
        floor = tl.inline_asm_elementwise(
            "fma.rm.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [highest.to(tl.float32), 1.0 / scale, anchor],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        tl.store(out + query, floor)
    else:
        tl.store(out + query, float("inf"))
