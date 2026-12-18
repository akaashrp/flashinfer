import os, sys

EXAMPLE_DIR = "cutlass/examples/python/CuTeDSL/blackwell"
HOST_ROOTFS = ""  # root of an unpacked container that holds the CUTLASS examples


def example_path():
    p = os.path.join(EXAMPLE_DIR, "mixed_input_gemm.py")
    return p if os.path.exists(p) else HOST_ROOTFS + p


VENDOR_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vendor", "cutlass-b46b16d0"
)


def load_example(source="pinned"):
    if source == "image":
        d = os.path.dirname(example_path())
        if d not in sys.path:
            sys.path.insert(0, d)
        import mixed_input_gemm as mig

        return mig
    if VENDOR_ROOT not in sys.path:
        sys.path.insert(0, VENDOR_ROOT)
    import blackwell.mixed_input_gemm.mixed_input_gemm as mig

    return mig


def grid():
    out = []
    for two_cta in (False, True):
        for nt in (32, 64, 128, 256):
            for kt in (64, 128):
                for cd in ("Float32", "BFloat16"):
                    out.append(
                        dict(
                            mma_tiler_mnk=(256 if two_cta else 128, nt, kt),
                            cluster_shape_mn=(2, 1) if two_cta else (1, 1),
                            use_2cta_instrs=two_cta,
                            c_dtype=cd,
                        )
                    )
    return out


def cfg_name(c):
    t = c["mma_tiler_mnk"]
    return f"{'2cta' if c['use_2cta_instrs'] else '1cta'}-m{t[0]}n{t[1]}k{t[2]}-{c['c_dtype']}"


def can_implement(mig, cutlass, c, V, N, K):
    return mig.MixedInputGemmKernel.can_implement(
        (V, N, K, 1),
        cutlass.Int8,
        cutlass.BFloat16,
        getattr(cutlass, c["c_dtype"]),
        "k",
        "k",
        "m",
        0,
        0,
        c["mma_tiler_mnk"],
        c["cluster_shape_mn"],
        c["use_2cta_instrs"],
        True,
    )


def make_kernel(mig, cutlass, c):
    import inspect

    args = [
        0,
        0,
        cutlass.Float32,
        c["use_2cta_instrs"],
        c["mma_tiler_mnk"],
        c["cluster_shape_mn"],
        True,
    ]
    if "shuffle_a" in inspect.signature(mig.MixedInputGemmKernel.__init__).parameters:
        args.append(False)  # shuffle applies to int4 only
    return mig.MixedInputGemmKernel(*args)


def fake_operands(cutlass, cute, c):
    """Symbolic V, N and K so one compile serves both banks and every width at a configuration."""
    sv = cute.sym_int(divisibility=8)
    sn = cute.sym_int(divisibility=8)
    sk = cute.sym_int(divisibility=128)
    mk = cute.runtime.make_fake_compact_tensor
    a = mk(cutlass.Int8, (sv, sk, 1), stride_order=(1, 0, 2), assumed_align=16)
    b = mk(cutlass.BFloat16, (sn, sk, 1), stride_order=(1, 0, 2), assumed_align=16)
    cc = mk(
        getattr(cutlass, c["c_dtype"]),
        (sv, sn, 1),
        stride_order=(0, 1, 2),
        assumed_align=16,
    )
    return a, b, cc


def max_active_clusters(c, sms=148):
    return sms // (c["cluster_shape_mn"][0] * c["cluster_shape_mn"][1])


def compile_config(mig, cutlass, cute, c, sms=148):
    k = make_kernel(mig, cutlass, c)
    a, b, cc = fake_operands(cutlass, cute, c)
    stream = cute.runtime.make_fake_stream()
    return cute.compile(k, a, None, b, cc, max_active_clusters(c, sms), stream)
