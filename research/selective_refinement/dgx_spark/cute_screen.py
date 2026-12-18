from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def address(tensor: cute.Tensor, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), tensor.iterator.llvm_ptr, loc=loc, ip=ip))


def _asm(result, operands, text, constraints, side_effects, loc, ip):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load16(at: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """16 bytes of read-only global memory as four words."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(at).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def load16_shared(
    at: Int32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(at).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def store16_shared(
    at: Int32, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
):
    _asm(
        None,
        [Int32(at).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def shared_address(pointer: cute.Pointer, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.ptrtoint(T.i32(), pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def store_word(at: Int64, value: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(at).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def mma_s8(
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Int32, Int32, Int32, Int32]:
    """D = A (16 x 32, INT8) * B (32 x 8, INT8) + C, INT32, no saturation."""
    operands = [
        Uint32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)
    ] + [Int32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)]
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        operands,
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        False,
        loc,
        ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


class Int8Screen:
    """`bank32`, `codes32` and `dot` are flat INT32 views: bank [V, D] INT8 row-major, codes
    [32, D] INT8 row-major, dot [32, V] INT32 row-major."""

    QUERIES = 32

    def __init__(
        self,
        vocab,
        dim,
        warps=16,
        frags=1,
        shared_codes=False,
        read_only=False,
        blocks_per_sm=0,
    ):
        if dim % 64 or vocab % (16 * frags * warps):
            raise ValueError("K must be a multiple of 64 and V of the rows per block")
        self.vocab, self.dim, self.warps, self.frags = vocab, dim, warps, frags
        self.shared_codes, self.read_only = shared_codes, read_only
        self.rows_per_block = 16 * frags * warps
        self.grid = vocab // self.rows_per_block
        self.threads = 32 * warps
        self.blocks_per_sm = blocks_per_sm

    @cute.jit
    def __call__(
        self,
        bank32: cute.Tensor,
        codes32: cute.Tensor,
        dot: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.blocks_per_sm):
            self.kernel(bank32, codes32, dot).launch(
                grid=(self.grid, 1, 1),
                block=[self.threads, 1, 1],
                min_blocks_per_mp=self.blocks_per_sm,
                stream=stream,
            )
        else:
            self.kernel(bank32, codes32, dot).launch(
                grid=(self.grid, 1, 1), block=[self.threads, 1, 1], stream=stream
            )

    @cute.kernel
    def kernel(self, bank32: cute.Tensor, codes32: cute.Tensor, dot: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        group = lane >> Int32(2)
        member = lane & Int32(3)
        dim, vocab, frags = self.dim, self.vocab, self.frags
        row = (
            Int32(bidx) * Int32(self.rows_per_block) + warp * Int32(16 * frags) + group
        )
        lead = Int64(member) * Int64(16)
        weights = address(bank32) + Int64(row) * Int64(dim) + lead

        codes_shared = Int32(0)
        if cutlass.const_expr(self.shared_codes):
            smem = cutlass.utils.SmemAllocator()
            buffer = smem.allocate_array(Uint32, self.QUERIES * dim // 4, 16)
            codes_shared = shared_address(buffer)
            source = address(codes32)
            at = tid
            while at < Int32(self.QUERIES * dim // 16):
                w0, w1, w2, w3 = load16(source + Int64(at) * Int64(16))
                store16_shared(codes_shared + at * Int32(16), w0, w1, w2, w3)
                at += Int32(self.threads)
            cute.arch.sync_threads()
        queries = address(codes32) + Int64(group) * Int64(dim) + lead
        queries_shared = codes_shared + group * Int32(dim) + member * Int32(16)

        acc = cute.make_rmem_tensor((frags * 16,), Int32)
        for i in cutlass.range_constexpr(frags * 16):
            acc[i] = Int32(0)

        for chunk in cutlass.range(dim // 64, unroll=1):
            step = Int64(chunk) * Int64(64)
            for f in cutlass.range_constexpr(frags):
                base = weights + Int64(f * 16 * dim) + step
                w0, w1, w2, w3 = load16(base)
                x0, x1, x2, x3 = load16(base + Int64(8 * dim))
                for j in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self.shared_codes):
                        y0, y1, y2, y3 = load16_shared(
                            queries_shared
                            + Int32(8 * j * dim)
                            + Int32(chunk) * Int32(64)
                        )
                    else:
                        y0, y1, y2, y3 = load16(queries + Int64(8 * j * dim) + step)
                    o = f * 16 + j * 4
                    if cutlass.const_expr(self.read_only):
                        acc[o] = acc[o] ^ Int32(w0 ^ x0 ^ y0)
                        acc[o + 1] = acc[o + 1] ^ Int32(w1 ^ x1 ^ y1)
                        acc[o + 2] = acc[o + 2] ^ Int32(w2 ^ x2 ^ y2)
                        acc[o + 3] = acc[o + 3] ^ Int32(w3 ^ x3 ^ y3)
                    else:
                        c0, c1, c2, c3 = mma_s8(
                            acc[o],
                            acc[o + 1],
                            acc[o + 2],
                            acc[o + 3],
                            w0,
                            x0,
                            w1,
                            x1,
                            y0,
                            y1,
                        )
                        c0, c1, c2, c3 = mma_s8(c0, c1, c2, c3, w2, x2, w3, x3, y2, y3)
                        acc[o] = c0
                        acc[o + 1] = c1
                        acc[o + 2] = c2
                        acc[o + 3] = c3

        # Accumulator i of a group-of-8 result: row g (i < 2) or g + 8, query 2 * member + (i & 1).
        out = address(dot)
        for f in cutlass.range_constexpr(frags):
            for j in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(4):
                    query = Int32(8 * j + (i & 1)) + member * Int32(2)
                    column = row + Int32(f * 16 + 8 * (i >> 1))
                    store_word(
                        out + (Int64(query) * Int64(vocab) + Int64(column)) * Int64(4),
                        acc[f * 16 + j * 4 + i],
                    )


class SlabScreen:
    """The same product with the weights staged through shared memory one K slab at a time.

    Reading the bank straight into fragments costs memory throughput on GB10: a warp
    instruction then covers 64 bytes of each of eight rows, and the whole bank reads in
    2.56 ms that way against 2.13 ms as one contiguous stream (floor.py). Here a block owns
    `rows` vocabulary rows and walks K in slabs of `slab` bytes. For each slab every thread
    copies 16-byte pieces of the block's rows (a warp instruction covers 512 contiguous bytes
    of a row at slab 512, two rows at 256) and of the 32 query rows into shared memory, then
    the first rows / 16 warps run the MMA steps of that slab from shared memory.

    Rows are stored with a pitch of slab + 64 bytes. The pitch is 16 words modulo 32, so the
    32 four-word fragment loads of a warp instruction touch every bank four times.
    """

    QUERIES = 32

    def __init__(
        self, vocab, dim, rows=256, slab=256, threads=512, tiles=False, skip=""
    ):
        if slab % 128 or dim % slab or vocab % rows or rows % 16 or threads % 32:
            raise ValueError("Unsupported slab shape")
        if threads < 2 * rows or (rows * slab // 16) % threads or tiles and rows != 256:
            raise ValueError("Unsupported block shape")
        self.vocab, self.dim, self.rows, self.slab, self.threads = (
            vocab,
            dim,
            rows,
            slab,
            threads,
        )
        self.pitch = slab + 64
        self.grid = vocab // rows
        self.tiles = tiles
        self.skip = skip  # timing diagnostics only: "mma", "store", "codes"

    @cute.jit
    def __call__(
        self,
        bank32: cute.Tensor,
        codes32: cute.Tensor,
        dot: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(bank32, codes32, dot).launch(
            grid=(self.grid, 1, 1), block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, bank32: cute.Tensor, codes32: cute.Tensor, dot: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        group = lane >> Int32(2)
        member = lane & Int32(3)
        dim, vocab, rows, slab, pitch = (
            self.dim,
            self.vocab,
            self.rows,
            self.slab,
            self.pitch,
        )
        threads, queries = self.threads, self.QUERIES
        pieces = slab // 16
        shift = pieces.bit_length() - 1
        first = Int32(bidx) * Int32(rows)

        smem = cutlass.utils.SmemAllocator()
        staged = shared_address(
            smem.allocate_array(Uint32, rows * pitch // 4, byte_alignment=16)
        )
        staged_codes = shared_address(
            smem.allocate_array(Uint32, queries * pitch // 4, byte_alignment=16)
        )
        bank = address(bank32) + Int64(first) * Int64(dim)
        codes = address(codes32)
        mine = staged + (warp * Int32(16) + group) * Int32(pitch) + member * Int32(16)
        mine_codes = staged_codes + group * Int32(pitch) + member * Int32(16)

        acc = cute.make_rmem_tensor((16,), Int32)
        for i in cutlass.range_constexpr(16):
            acc[i] = Int32(0)

        for part in cutlass.range(dim // slab, unroll=1):
            offset = Int64(part) * Int64(slab)
            for turn in cutlass.range(rows * pieces // threads, unroll=1):
                index = turn * Int32(threads) + tid
                r = index >> Int32(shift)
                o = (index & Int32(pieces - 1)) * Int32(16)
                w0, w1, w2, w3 = load16(
                    bank + Int64(r) * Int64(dim) + offset + Int64(o)
                )
                store16_shared(staged + r * Int32(pitch) + o, w0, w1, w2, w3)
            for turn in cutlass.range_constexpr(
                (queries * pieces + threads - 1) // threads
            ):
                index = Int32(turn * threads) + tid
                if index < Int32(queries * pieces) and cutlass.const_expr(
                    "codes" not in self.skip
                ):
                    r = index >> Int32(shift)
                    o = (index & Int32(pieces - 1)) * Int32(16)
                    w0, w1, w2, w3 = load16(
                        codes + Int64(r) * Int64(dim) + offset + Int64(o)
                    )
                    store16_shared(staged_codes + r * Int32(pitch) + o, w0, w1, w2, w3)
            cute.arch.sync_threads()
            if warp < Int32(rows // 16) and cutlass.const_expr("mma" not in self.skip):
                for c in cutlass.range_constexpr(slab // 64):
                    w0, w1, w2, w3 = load16_shared(mine + Int32(64 * c))
                    x0, x1, x2, x3 = load16_shared(mine + Int32(8 * pitch + 64 * c))
                    for j in cutlass.range_constexpr(4):
                        y0, y1, y2, y3 = load16_shared(
                            mine_codes + Int32(8 * j * pitch + 64 * c)
                        )
                        o4 = j * 4
                        c0, c1, c2, c3 = mma_s8(
                            acc[o4],
                            acc[o4 + 1],
                            acc[o4 + 2],
                            acc[o4 + 3],
                            w0,
                            x0,
                            w1,
                            x1,
                            y0,
                            y1,
                        )
                        c0, c1, c2, c3 = mma_s8(c0, c1, c2, c3, w2, x2, w3, x3, y2, y3)
                        acc[o4] = c0
                        acc[o4 + 1] = c1
                        acc[o4 + 2] = c2
                        acc[o4 + 3] = c3
            cute.arch.sync_threads()

        if warp < Int32(rows // 16) and cutlass.const_expr("store" not in self.skip):
            out = address(dot)
            row = first + warp * Int32(16) + group
            for j in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(4):
                    query = Int32(8 * j + (i & 1)) + member * Int32(2)
                    column = row + Int32(8 * (i >> 1))
                    store_word(
                        out + (Int64(query) * Int64(vocab) + Int64(column)) * Int64(4),
                        acc[j * 4 + i],
                    )


# ---- FP32 arithmetic on bit patterns ------------------------------------------------------
# The fused epilogue must reproduce head.cu `bound()` bit for bit (that file is built with
# --fmad=false). Every FP32 value is therefore carried as its 32-bit pattern, and each
# operation is one PTX instruction with an explicit rounding mode, which can be neither
# contracted into a fused multiply-add nor reordered.


def _binary(instruction):
    @dsl_user_op
    def op(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .f32 x, y, z; mov.b32 x, $1; mov.b32 y, $2; "
                + instruction
                + " z, x, y; mov.b32 $0, z; }",
                "=r,r,r",
                False,
                loc,
                ip,
            )
        )

    return op


def _compare(relation):
    @dsl_user_op
    def op(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                ],
                "{ .reg .f32 x, y; .reg .pred p; mov.b32 x, $1; mov.b32 y, $2; setp."
                + relation
                + ".f32 p, x, y; selp.u32 $0, 1, 0, p; }",
                "=r,r,r",
                False,
                loc,
                ip,
            )
        )

    return op


fmul, fadd, fsub = _binary("mul.rn.f32"), _binary("add.rn.f32"), _binary("sub.rn.f32")
fmin, fmax = _binary("min.f32"), _binary("max.f32")
fgt, feq = _compare("gt"), _compare("eq")


@dsl_user_op
def from_int(value: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 z; cvt.rn.f32.s32 z, $1; mov.b32 $0, z; }",
            "=r,r",
            False,
            loc,
            ip,
        )
    )


def _unary(text, constraints, side_effects=False):
    @dsl_user_op
    def op(a, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [a.ir_value(loc=loc, ip=ip)],
                text,
                constraints,
                side_effects,
                loc,
                ip,
            )
        )

    return op


load_word = _unary("ld.global.u32 $0, [$1];", "=r,l", True)
load_word_const = _unary("ld.global.nc.u32 $0, [$1];", "=r,l", True)
load_byte = _unary("ld.global.u8 $0, [$1];", "=r,l", True)
reverse_bits = _unary("brev.b32 $0, $1;", "=r,r")


@dsl_user_op
def load16_coherent(
    at: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """16 bytes of global memory that an earlier kernel of the same call wrote."""
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(at).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def store16(
    at: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None
):
    _asm(
        None,
        [Int64(at).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def store_bits(at: Int64, value: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(at).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def store_half_shared(at: Int32, value: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(at).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.u16 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def or_word(at: Int64, value: Uint32, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [Int64(at).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "atom.global.or.b32 $0, [$1], $2;",
        "=r,l,r",
        True,
        loc,
        ip,
    )


def _exchange(distance):
    @dsl_user_op
    def op(a: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(a).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, %d, 0x1f, 0xffffffff;" % distance,
                "=r,r",
                True,
                loc,
                ip,
            )
        )

    return op


EXCHANGE = tuple(_exchange(d) for d in (4, 8, 16))


def bits_of(value):
    import struct

    return struct.unpack("<I", struct.pack("<f", value))[0]


def pick(flag, a, b):
    """a where flag is 1, b where it is 0 (flag is a Uint32 holding 0 or 1)."""
    mask = Uint32(0) - flag
    return (a & mask) | (b & ~mask)


def truth(condition):
    return cutlass.select_(condition, Uint32(1), Uint32(0))


def next_up(u):
    """nextafterf(x, +inf) on the bit pattern."""
    magnitude = u & Uint32(0x7FFFFFFF)
    moved = pick(u >> Uint32(31), u - Uint32(1), u + Uint32(1))
    moved = pick(truth(magnitude == Uint32(0)), Uint32(1), moved)
    return pick(
        truth(magnitude > Uint32(0x7F800000)) | truth(u == Uint32(0x7F800000)), u, moved
    )


def next_down(u):
    """nextafterf(x, -inf) on the bit pattern."""
    magnitude = u & Uint32(0x7FFFFFFF)
    moved = pick(u >> Uint32(31), u + Uint32(1), u - Uint32(1))
    moved = pick(truth(magnitude == Uint32(0)), Uint32(0x80000001), moved)
    return pick(
        truth(magnitude > Uint32(0x7F800000)) | truth(u == Uint32(0xFF800000)), u, moved
    )


def to_bf16(u):
    """Round to nearest even BF16; returns the 16-bit word in the low half."""
    word, rest = u >> Uint32(16), u & Uint32(0xFFFF)
    up = truth(rest > Uint32(0x8000)) | (
        truth(rest == Uint32(0x8000)) & (word & Uint32(1))
    )
    return pick(
        truth((u & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000)), Uint32(0x7FFF), word + up
    )


class FusedScreen:
    QUERIES = 32
    ROWS = 256

    def __init__(self, vocab, dim, gamma, slab=256, skip=""):
        # `skip` is for timing diagnostics only: "plane" leaves out the store of the bound
        # plane, "bounds" the whole epilogue.
        self.skip = skip
        if slab % 128 or dim % slab or vocab % self.ROWS:
            raise ValueError("Unsupported slab shape")
        self.vocab, self.dim, self.slab = vocab, dim, slab
        self.rows, self.threads = self.ROWS, 2 * self.ROWS
        self.pitch = slab + 64
        if self.rows * self.pitch < 16384 + 8192:
            raise ValueError(
                "The staging area is reused by the epilogue and is too small"
            )
        self.grid = vocab // self.rows
        self.gamma = bits_of(gamma)

    @cute.jit
    def __call__(
        self,
        bank32: cute.Tensor,
        codes32: cute.Tensor,
        q: cute.Tensor,
        wmeta: cute.Tensor,
        plane: cute.Tensor,
        flagged: cute.Tensor,
        ctl: cute.Tensor,
        state: cute.Tensor,
        high: cute.Tensor,
        best_value: cute.Tensor,
        best_column: cute.Tensor,
        tile_high: cute.Tensor,
        tile_low: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            bank32,
            codes32,
            q,
            wmeta,
            plane,
            flagged,
            ctl,
            state,
            high,
            best_value,
            best_column,
            tile_high,
            tile_low,
        ).launch(grid=(self.grid, 1, 1), block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        bank32: cute.Tensor,
        codes32: cute.Tensor,
        q: cute.Tensor,
        wmeta: cute.Tensor,
        plane: cute.Tensor,
        flagged: cute.Tensor,
        ctl: cute.Tensor,
        state: cute.Tensor,
        high: cute.Tensor,
        best_value: cute.Tensor,
        best_column: cute.Tensor,
        tile_high: cute.Tensor,
        tile_low: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        group = lane >> Int32(2)
        member = lane & Int32(3)
        dim, vocab, rows, slab, pitch = (
            self.dim,
            self.vocab,
            self.rows,
            self.slab,
            self.pitch,
        )
        threads, queries = self.threads, self.QUERIES
        pieces = slab // 16
        shift = pieces.bit_length() - 1
        first = Int32(bidx) * Int32(rows)

        smem = cutlass.utils.SmemAllocator()
        staged = shared_address(
            smem.allocate_array(Uint32, rows * pitch // 4, byte_alignment=16)
        )
        staged_codes = shared_address(
            smem.allocate_array(Uint32, queries * pitch // 4, byte_alignment=16)
        )
        bank = address(bank32) + Int64(first) * Int64(dim)
        codes = address(codes32)
        mine = staged + (warp * Int32(16) + group) * Int32(pitch) + member * Int32(16)
        mine_codes = staged_codes + group * Int32(pitch) + member * Int32(16)

        acc = cute.make_rmem_tensor((16,), Int32)
        for i in cutlass.range_constexpr(16):
            acc[i] = Int32(0)

        for part in cutlass.range(dim // slab, unroll=1):
            offset = Int64(part) * Int64(slab)
            for turn in cutlass.range(rows * pieces // threads, unroll=1):
                index = turn * Int32(threads) + tid
                r = index >> Int32(shift)
                o = (index & Int32(pieces - 1)) * Int32(16)
                w0, w1, w2, w3 = load16(
                    bank + Int64(r) * Int64(dim) + offset + Int64(o)
                )
                store16_shared(staged + r * Int32(pitch) + o, w0, w1, w2, w3)
            for turn in cutlass.range_constexpr(
                (queries * pieces + threads - 1) // threads
            ):
                index = Int32(turn * threads) + tid
                if index < Int32(queries * pieces):
                    r = index >> Int32(shift)
                    o = (index & Int32(pieces - 1)) * Int32(16)
                    w0, w1, w2, w3 = load16_coherent(
                        codes + Int64(r) * Int64(dim) + offset + Int64(o)
                    )
                    store16_shared(staged_codes + r * Int32(pitch) + o, w0, w1, w2, w3)
            cute.arch.sync_threads()
            for c in cutlass.range_constexpr(slab // 64):
                w0, w1, w2, w3 = load16_shared(mine + Int32(64 * c))
                x0, x1, x2, x3 = load16_shared(mine + Int32(8 * pitch + 64 * c))
                for j in cutlass.range_constexpr(4):
                    y0, y1, y2, y3 = load16_shared(
                        mine_codes + Int32(8 * j * pitch + 64 * c)
                    )
                    o4 = j * 4
                    c0, c1, c2, c3 = mma_s8(
                        acc[o4],
                        acc[o4 + 1],
                        acc[o4 + 2],
                        acc[o4 + 3],
                        w0,
                        x0,
                        w1,
                        x1,
                        y0,
                        y1,
                    )
                    c0, c1, c2, c3 = mma_s8(c0, c1, c2, c3, w2, x2, w3, x3, y2, y3)
                    acc[o4] = c0
                    acc[o4 + 1] = c1
                    acc[o4 + 2] = c2
                    acc[o4 + 3] = c3
            cute.arch.sync_threads()

        if cutlass.const_expr("bounds" not in self.skip):
            self.epilogue(
                acc,
                tid,
                bidx,
                wmeta,
                q,
                plane,
                flagged,
                ctl,
                state,
                high,
                best_value,
                best_column,
                tile_high,
                tile_low,
                staged,
            )

    @cute.jit
    def epilogue(
        self,
        acc,
        tid,
        bidx,
        wmeta,
        q,
        plane,
        flagged,
        ctl,
        state,
        high,
        best_value,
        best_column,
        tile_high,
        tile_low,
        staged,
    ):
        """Bounds of this thread's two columns against its eight queries, then the tile."""
        vocab, threads, queries, rows = (
            self.vocab,
            self.threads,
            self.QUERIES,
            self.rows,
        )
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        group = lane >> Int32(2)
        member = lane & Int32(3)
        first = Int32(bidx) * Int32(rows)
        live = Int32(load_word(address(ctl)))
        local = warp * Int32(16) + group  # column in the tile; second is + 8
        meta = address(wmeta)
        one, tiny, floor_ = (
            Uint32(bits_of(1.00001)),
            Uint32(bits_of(0.000001)),
            Uint32(bits_of(1.0e-25)),
        )
        gamma = Uint32(self.gamma)
        w_scale = cute.make_rmem_tensor((2,), Uint32)
        w_norm = cute.make_rmem_tensor((2,), Uint32)
        w_err = cute.make_rmem_tensor((2,), Uint32)
        w_coded = cute.make_rmem_tensor((2,), Uint32)
        penalized = cute.make_rmem_tensor((2,), Uint32)
        for sel in cutlass.range_constexpr(2):
            at = meta + Int64(first + local + Int32(8 * sel)) * Int64(4)
            w_scale[sel] = load_word_const(at)
            w_norm[sel] = load_word_const(at + Int64(4 * vocab))
            w_err[sel] = load_word_const(at + Int64(8 * vocab))
            w_coded[sel] = load_word_const(at + Int64(12 * vocab))
            penalized[sel] = load_byte(
                address(flagged) + Int64(first + local + Int32(8 * sel))
            )

        best = cute.make_rmem_tensor((8,), Uint32)  # value bits
        key = cute.make_rmem_tensor((8,), Uint32)  # bit-reversed column in the tile
        top = cute.make_rmem_tensor((8,), Uint32)  # largest upper bound
        bottom = cute.make_rmem_tensor((8,), Uint32)  # largest lower bound
        bad = Uint32(0)
        for j in cutlass.range_constexpr(4):
            for b in cutlass.range_constexpr(2):
                slot = 2 * j + b
                query = Int32(8 * j + b) + member * Int32(2)
                q_scale, q_norm, q_err, q_coded = load16_coherent(
                    address(q) + Int64(query) * Int64(16)
                )
                alive = truth(query < live)
                for sel in cutlass.range_constexpr(2):
                    center = fmul(
                        fmul(from_int(acc[4 * j + b + 2 * sel]), q_scale), w_scale[sel]
                    )
                    radius = fmin(
                        fadd(fmul(q_err, w_norm[sel]), fmul(q_coded, w_err[sel])),
                        fadd(fmul(q_err, w_coded[sel]), fmul(q_norm, w_err[sel])),
                    )
                    radius = fadd(radius, fmul(fmul(gamma, q_norm), w_norm[sel]))
                    radius = fadd(
                        fadd(
                            fmul(radius, one), fmul(tiny, center & Uint32(0x7FFFFFFF))
                        ),
                        floor_,
                    )
                    low16 = to_bf16(next_down(fsub(center, radius)))
                    high16 = to_bf16(next_up(fadd(center, radius)))
                    wild = truth((low16 & Uint32(0x7F80)) == Uint32(0x7F80)) | truth(
                        (high16 & Uint32(0x7F80)) == Uint32(0x7F80)
                    )
                    bad = bad | (wild & alive)
                    column = local + Int32(8 * sel)
                    store_half_shared(
                        staged + (query * Int32(256) + column) * Int32(2), high16
                    )
                    penalty = Uint32(0)
                    if penalized[sel] != Uint32(0):
                        penalty = load_word(
                            address(plane)
                            + (Int64(query) * Int64(vocab) + Int64(first + column))
                            * Int64(4)
                        )
                    value = fadd(center, penalty)
                    upper = fadd(high16 << Uint32(16), penalty)
                    lower = fadd(low16 << Uint32(16), penalty)
                    order = reverse_bits(Uint32(column)) >> Uint32(24)
                    if cutlass.const_expr(sel == 0):
                        best[slot] = value
                        key[slot] = order
                        top[slot] = upper
                        bottom[slot] = lower
                    else:
                        take = fgt(value, best[slot]) | (
                            feq(value, best[slot]) & truth(order < key[slot])
                        )
                        best[slot] = pick(take, value, best[slot])
                        key[slot] = pick(take, order, key[slot])
                        top[slot] = fmax(top[slot], upper)
                        bottom[slot] = fmax(bottom[slot], lower)

        # The eight threads of a warp with the same `member` hold the same eight queries.
        for level in cutlass.range_constexpr(3):
            for slot in cutlass.range_constexpr(8):
                other, other_key = (
                    EXCHANGE[level](best[slot]),
                    EXCHANGE[level](key[slot]),
                )
                other_top, other_bottom = (
                    EXCHANGE[level](top[slot]),
                    EXCHANGE[level](bottom[slot]),
                )
                take = fgt(other, best[slot]) | (
                    feq(other, best[slot]) & truth(other_key < key[slot])
                )
                best[slot] = pick(take, other, best[slot])
                key[slot] = pick(take, other_key, key[slot])
                top[slot] = fmax(top[slot], other_top)
                bottom[slot] = fmax(bottom[slot], other_bottom)
        partial = staged + Int32(16384)  # [16 warps][32 queries][4 words]
        if group == Int32(0):
            for j in cutlass.range_constexpr(4):
                for b in cutlass.range_constexpr(2):
                    slot = 2 * j + b
                    query = Int32(8 * j + b) + member * Int32(2)
                    store16_shared(
                        partial + (warp * Int32(32) + query) * Int32(16),
                        best[slot],
                        key[slot],
                        top[slot],
                        bottom[slot],
                    )
        if bad != Uint32(0):
            or_word(address(state) + Int64(4), Uint32(1))
        cute.arch.sync_threads()

        # Bound plane: each query row of the tile as one 512-byte run.
        target = address(high) + Int64(first) * Int64(2)
        for turn in cutlass.range_constexpr(
            0 if "plane" in self.skip else queries * 512 // (16 * threads)
        ):
            index = Int32(turn * threads) + tid
            h0, h1, h2, h3 = load16_shared(staged + index * Int32(16))
            store16(
                target
                + Int64(index >> Int32(5)) * Int64(2 * vocab)
                + Int64(index & Int32(31)) * Int64(16),
                h0,
                h1,
                h2,
                h3,
            )
        if tid < live:
            value, order, upper, lower = load16_shared(partial + tid * Int32(16))
            for other_warp in cutlass.range_constexpr(1, 16):
                v, k, u, l = load16_shared(
                    partial + (Int32(other_warp * 32) + tid) * Int32(16)
                )
                take = fgt(v, value) | (feq(v, value) & truth(k < order))
                value = pick(take, v, value)
                order = pick(take, k, order)
                upper = fmax(upper, u)
                lower = fmax(lower, l)
            at = (Int64(tid) * Int64(vocab // 256) + Int64(bidx)) * Int64(4)
            store_bits(address(best_value) + at, value)
            store_bits(
                address(best_column) + at,
                Uint32(first) + (reverse_bits(order) >> Uint32(24)),
            )
            store_bits(address(tile_high) + at, upper)
            store_bits(address(tile_low) + at, lower)


class Screen:
    def __init__(self, torch, bank, codes, dot, **options):
        from cutlass.cute.runtime import from_dlpack

        if not (bank.is_contiguous() and codes.is_contiguous() and dot.is_contiguous()):
            raise ValueError("The screen needs contiguous operands")
        if (
            bank.dtype != torch.int8
            or codes.dtype != torch.int8
            or dot.dtype != torch.int32
        ):
            raise ValueError("The screen is INT8 x INT8 -> INT32")
        vocab, dim = bank.shape
        if codes.shape != (32, dim) or dot.shape != (32, vocab):
            raise ValueError("The screen is built for 32 query rows")
        if bank.data_ptr() % 16 or codes.data_ptr() % 16:
            raise ValueError("Operands must be 16-byte aligned")
        self.torch = torch
        self.kernel = (SlabScreen if "slab" in options else Int8Screen)(
            vocab, dim, **options
        )
        self.views = (
            bank.view(torch.int32).reshape(-1),
            codes.view(torch.int32).reshape(-1),
            dot.reshape(-1),
        )
        self.args = tuple(from_dlpack(view) for view in self.views)
        self.compiled = cute.compile(self.kernel, *self.args, self._stream())

    def _stream(self):
        return cuda.CUstream(self.torch.cuda.current_stream().cuda_stream)

    def __call__(self):
        self.compiled(*self.args, self._stream())


class Fused(Screen):
    """FusedScreen bound to the head's buffers. `high` is an INT16 tensor [32, V]."""

    def __init__(
        self,
        torch,
        bank,
        codes,
        q,
        wmeta,
        plane,
        flagged,
        ctl,
        state,
        high,
        best_value,
        best_column,
        tile_high,
        tile_low,
        gamma,
        slab=256,
        skip="",
    ):
        from cutlass.cute.runtime import from_dlpack

        vocab, dim = bank.shape
        tiles = vocab // 256
        expect = (
            (bank, torch.int8, (vocab, dim)),
            (codes, torch.int8, (32, dim)),
            (q, torch.float32, (32, 4)),
            (wmeta, torch.float32, (4, vocab)),
            (plane, torch.float32, (32, vocab)),
            (flagged, torch.uint8, (vocab,)),
            (ctl, torch.int32, (4,)),
            (state, torch.int32, (4,)),
            (high, torch.int16, (32, vocab)),
            (best_value, torch.float32, (32, tiles)),
            (best_column, torch.int32, (32, tiles)),
            (tile_high, torch.float32, (32, tiles)),
            (tile_low, torch.float32, (32, tiles)),
        )
        for tensor, dtype, shape in expect:
            if (
                tensor.dtype != dtype
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"Fused screen operand {dtype} {shape} has {tensor.dtype} {tuple(tensor.shape)}"
                )
            if tensor.data_ptr() % 16:
                raise ValueError("Operands must be 16-byte aligned")
        self.torch = torch
        self.kernel = FusedScreen(vocab, dim, gamma, slab=slab, skip=skip)
        self.views = (
            bank.view(torch.int32).reshape(-1),
            codes.view(torch.int32).reshape(-1),
            q.reshape(-1),
            wmeta.reshape(-1),
            plane.reshape(-1),
            flagged,
            ctl,
            state,
            high.reshape(-1),
            best_value.reshape(-1),
            best_column.reshape(-1),
            tile_high.reshape(-1),
            tile_low.reshape(-1),
        )
        self.args = tuple(from_dlpack(view) for view in self.views)
        self.compiled = cute.compile(self.kernel, *self.args, self._stream())
