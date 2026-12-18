import triton
import triton.language as tl


@triton.jit
def group_maxima(
    logits, penalties, output, V: tl.constexpr, PITCH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = group[:, None] * 8 + tl.arange(0, 8)[None, :]
    inside = col < V
    value = tl.load(logits + row * V + col, inside, 0).to(tl.float32)
    penalty = tl.load(penalties + row * PITCH + col, inside, 0)
    adjusted = tl.where(inside, value + penalty, float("-inf"))
    maximum = tl.max(adjusted, axis=1)
    tl.store(output + row * (V // 8) + group, maximum, group < V // 8)


@triton.jit
def expand_top_groups(
    logits,
    penalties,
    groups,
    values,
    ids,
    V: tl.constexpr,
    PITCH: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, 8 * K)
    group = tl.load(groups + row * K + slot // 8).to(tl.int32)
    col = group * 8 + slot % 8
    value = tl.load(logits + row * V + col).to(tl.float32)
    penalty = tl.load(penalties + row * PITCH + col)
    adjusted = value + penalty

    # Equal signed zeros compare as one value. Lower column IDs break remaining ties.
    bits = tl.where(adjusted == 0.0, 0.0, adjusted).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    keys = (ordered.to(tl.uint64) << 32) | (V - 1 - col).to(tl.uint64)
    keys = tl.sort(keys, descending=True)
    selected = V - 1 - keys.to(tl.uint32).to(tl.int32)
    keep = slot < K
    selected_value = tl.load(logits + row * V + selected, keep, 0).to(tl.float32)
    selected_penalty = tl.load(penalties + row * PITCH + selected, keep, 0)
    tl.store(values + row * K + slot, selected_value + selected_penalty, keep)
    tl.store(ids + row * K + slot, selected.to(tl.int64), keep)


# G16 keeps the original G8 specializations above unchanged.
@triton.jit
def group_maxima_width(
    logits,
    penalties,
    output,
    V: tl.constexpr,
    PITCH: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = group[:, None] * GROUP_WIDTH + tl.arange(0, GROUP_WIDTH)[None, :]
    inside = col < V
    value = tl.load(logits + row * V + col, inside, 0).to(tl.float32)
    penalty = tl.load(penalties + row * PITCH + col, inside, 0)
    adjusted = tl.where(inside, value + penalty, float("-inf"))
    maximum = tl.max(adjusted, axis=1)
    tl.store(
        output + row * (V // GROUP_WIDTH) + group, maximum, group < V // GROUP_WIDTH
    )


@triton.jit
def expand_top_groups_width(
    logits,
    penalties,
    groups,
    values,
    ids,
    V: tl.constexpr,
    PITCH: tl.constexpr,
    K: tl.constexpr,
    GROUP_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, GROUP_WIDTH * K)
    group = tl.load(groups + row * K + slot // GROUP_WIDTH).to(tl.int32)
    col = group * GROUP_WIDTH + slot % GROUP_WIDTH
    value = tl.load(logits + row * V + col).to(tl.float32)
    penalty = tl.load(penalties + row * PITCH + col)
    adjusted = value + penalty

    # Equal signed zeros compare as one value. Lower column IDs break remaining ties.
    bits = tl.where(adjusted == 0.0, 0.0, adjusted).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    keys = (ordered.to(tl.uint64) << 32) | (V - 1 - col).to(tl.uint64)
    keys = tl.sort(keys, descending=True)
    selected = V - 1 - keys.to(tl.uint32).to(tl.int32)
    keep = slot < K
    selected_value = tl.load(logits + row * V + selected, keep, 0).to(tl.float32)
    selected_penalty = tl.load(penalties + row * PITCH + selected, keep, 0)
    tl.store(values + row * K + slot, selected_value + selected_penalty, keep)
    tl.store(ids + row * K + slot, selected.to(tl.int64), keep)
