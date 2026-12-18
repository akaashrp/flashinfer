import hashlib, math, os, sys, time, traceback
import torch

import run_orient as O
import run_int as I
import probe_large as P
import run_e293 as R
import certified as E167
import w8_kernel as W

QWEN = ("qwen", "")  # directory of saved Qwen hidden states
GEMMA = ("gemma", "")  # directory of saved Gemma hidden states
GEMMA_ASSET = ""  # Gemma3-12B model directory
# (case, model, file, sha256 prefix, role)
CASES = ()  # (name, model, hidden-state file, SHA-256 prefix, role); the saved cases are not part of this copy
CONDS = O.CONDS
SELECT_REPS = 20
U24 = 2.0**-24
REL = 2.0**-8 / (1 - 2.0**-8)
POLICIES = ("f32", "bf16")
DTYPE = dict(f32=torch.float32, bf16=torch.bfloat16)
CDT = dict(f32="Float32", bf16="BFloat16")


def gamma(k):
    return 4 * k * U24 / (1 - 4 * k * U24)


def r16(n):
    return ((n + 15) // 16) * 16


def premise_violations(y, ref, absref, g, bf16_out, real):
    """(C_W) on real columns: |Y - sum| <= g*sum|.| (+ REL|Y| + 2^-133 for BF16 output). y [M, V]; ref/absref [V, M] FP64."""
    yt = y[:real].double().T
    tol = g * absref[:, :real] + (REL * yt.abs() + 2.0**-133 if bf16_out else 0.0)
    bad = ~((yt - ref[:, :real]).abs() <= tol)  # NaN counts as a violation
    ratio = (
        (yt - ref[:, :real]).abs() / absref[:, :real].clamp_min(1e-300)
    ).nan_to_num(nan=float("inf"))
    return int(bad.sum().item()), float(ratio.max().item())


def w_bounds(y, s, wn, we, wc, hn, g, bf16_out):
    yt = y.T.float()  # [V, M] view of the [M, V] output
    c = s[:, None].float() * yt  # FP32 product, RN
    ghi = math.nextafter(g, math.inf)
    a = (we.double() + ghi * (wc.double() + wn.double())) * (1 + 2.0**-50)
    e = (a[:, None] * hn[None, :] + 1e-6 * c.double().abs()) * 1.00001 + 1e-25
    if bf16_out:
        e = e + REL * s.double()[:, None] * yt.double().abs() * 1.00001 + 2.0**-120
    lo = (c.double() - e).float().to(torch.bfloat16).float()
    up = (c.double() + e).float().to(torch.bfloat16).float()
    return lo, up


def enclosure(lo, up, p, real, canon):
    """All-row enclosure of canonical scores p [V, M] on real columns; T1 union; winner containment."""
    lo, up, p = lo[:, :real], up[:, :real], p[:, :real]
    finite = bool(torch.isfinite(lo).all().item() and torch.isfinite(up).all().item())
    viol = int(((lo > p) | (up < p)).sum().item())
    tau = lo.max(0).values
    keep = (up >= tau[None, :]).any(1)
    rows = keep.nonzero().reshape(-1).to(torch.int32)
    contained = bool(keep[canon.to(keep.device)].all().item())
    pmax = p.max(0).values
    ties_kept = bool(keep[((p == pmax[None, :]).any(1))].all().item())
    return dict(
        finite=finite,
        violations=viol,
        union=int(rows.numel()),
        winners_contained=contained,
        all_maximizers_contained=ties_kept,
        ok=finite and viol == 0 and contained and ties_kept,
    ), rows


def select_best(sel):
    """Fastest valid configuration per policy from selection records; ties by grid order. None if none valid."""
    out = {}
    for pol in POLICIES:
        cands = [
            r
            for r in sel
            if r["policy"] == pol
            and r.get("status") == "valid"
            and isinstance(r.get("select_us"), float)
        ]
        out[pol] = (
            min(cands, key=lambda r: (r["select_us"], r["index"]))["index"]
            if cands
            else None
        )
    return out


# ---------------- GPU helpers ----------------


def w_operands(qw, h, out, fd, mig):
    """Dynamic-layout CuTe views of the existing torch tensors, built as the example's cute_tensor_like and its c_major-m
    mark_compact_shape_dynamic, without a copy."""
    V, K = qw.shape
    M = h.shape[0]
    a = qw.view(1, V, K).permute(1, 2, 0)  # (V, K, 1) stride (K, 1, VK)
    b = h.view(1, M, K).permute(1, 2, 0)  # (M, K, 1) stride (K, 1, MK)
    c = out.view(1, M, V).permute(
        2, 1, 0
    )  # (V, M, 1) stride (1, V, VM): physical [M, V]
    import cutlass.utils.mixed_input_helpers as MH

    ca = fd(a, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    cb = fd(b, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    cc = fd(c, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    cc = cc.mark_compact_shape_dynamic(
        mode=0, stride_order=(2, 1, 0), divisibility=MH.get_divisibility(V)
    )
    return (ca, cb, cc), dict(
        a=[list(a.shape), list(a.stride())],
        b=[list(b.shape), list(b.stride())],
        c=[list(c.shape), list(c.stride())],
        out_physical=[list(out.shape), list(out.stride())],
    )


def exact_w(qw, h):
    """FP64 sum q*h and sum |q*h| for all V rows and all M columns: [V, M] each (products exact in FP64)."""
    V = qw.shape[0]
    M = h.shape[0]
    ref = torch.empty((V, M), dtype=torch.float64, device=qw.device)
    ab = torch.empty_like(ref)
    hd = h.double()
    ha = hd.abs()
    for lo in range(0, V, I.CHUNK):
        q = qw[lo : lo + I.CHUNK].double()
        ref[lo : lo + I.CHUNK] = q @ hd.T
        ab[lo : lo + I.CHUNK] = q.abs() @ ha.T
    return ref, ab


def load_case(model, file, sha_prefix):
    p = os.path.join(model[1], file)
    raw = open(p, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(sha_prefix):
        raise RuntimeError(f"capture hash {sha[:8]} != frozen {sha_prefix}")
    x = torch.load(p, map_location="cpu", weights_only=False)
    md = x["metadata"]
    if model[0] == "gemma":
        m, real = int(md["M"]), int(md["r"])
        saved = torch.full((m,), -1, dtype=torch.long)
        saved[:real] = x["site_ids"].reshape(-1).long()[:real]
    else:
        m, real = int(md["m"]), int(md["real"])
        saved = x["expected"].reshape(-1).long()
    hb = x["hidden"].to(torch.bfloat16)
    if not torch.equal(hb.float(), x["hidden"].float()):
        raise RuntimeError("capture hidden rows are not BF16-exact")
    return p, sha, m, real, hb.cuda().contiguous(), saved


def int8_bank(ctx):
    V, d = ctx.W.shape
    qw = torch.empty((V, d), device="cuda", dtype=torch.int8)
    wm = torch.empty((V, 4), device="cuda", dtype=torch.float32)
    E167.encode[(V,)](
        ctx.W,
        qw,
        wm,
        V,
        d,
        1 << (d - 1).bit_length(),
        enable_fp_fusion=False,
        num_warps=4,
    )
    torch.cuda.synchronize()
    return qw, wm


def run_case(
    ctx, bank8, mig, cute, cutlass, fd, case, model, file, shap, role, res, rec, save
):
    p, sha, m, real, h, saved = load_case(model, file, shap)
    qw, wm = bank8
    V, K = qw.shape
    g = gamma(K)
    rec.update(
        model=model[0],
        capture=os.path.basename(p),
        sha256=sha,
        m=m,
        real=real,
        role=role,
        K=K,
        V=V,
        gamma=g,
        hidden_shape=list(h.shape),
        hidden_stride=list(h.stride()),
    )
    status = {}
    rec["status"] = status
    q, flash = R.qualify(ctx, f"{model[0]}/{file}", m, h, real, saved, None, ["lib16f"])
    s = q.get("selective", {}).get("lib16f", {})
    rec["C_qualify"] = dict(
        contract_gate=q.get("contract_gate"),
        gate=s.get("gate"),
        selective=s,
        full_heads_equal_flash64=q.get("full_heads_equal_flash64"),
        vs_saved=q.get("vs_saved"),
        reference_error=q.get("reference_error"),
    )
    c_ok = bool(q.get("contract_gate") and s.get("gate"))
    if c_ok:
        alt = torch.cat([torch.flip(h[:real], [0]).neg(), h[real:]]).contiguous()
        lc = P.lifecycle(ctx, "lib16f", m, h, real, flash["flash64"], alt)
        rec["C_lifecycle"] = lc
        c_ok = bool(lc["gate"])
    refs, _ = P.references(ctx, h, m, real)
    canon = P.first_max_min_id(refs["refine"], real)
    rec["canonical"] = dict(ids_vs_saved=int((canon.cpu() != saved[:real]).sum()))
    body = ctx.head("lib16f", m)
    ctx.real.fill_(real)
    o = body.run(h).clone()
    torch.cuda.synchronize()
    rec["C_canonical_ids_equal"] = int((o.reshape(-1)[:real].long() == canon).sum())
    c_ok = c_ok and rec["C_canonical_ids_equal"] == real
    graphs, outs = {}, {}
    if c_ok:
        try:
            gC, oC = P.graph_of(lambda: body.run(h))
            gC.replay()
            torch.cuda.synchronize()
            rec["C_graph_ids_equal_canonical"] = bool(
                torch.equal(oC.reshape(-1)[:real].long(), canon)
            )
            graphs["C"] = gC
            outs["C"] = (
                oC,
                canon,
                lambda o, c: bool(torch.equal(o.reshape(-1)[:real].long(), c)),
                -1,
            )
        except Exception:
            rec["C_graph_exception"] = traceback.format_exc()[-3000:]
    status["C"] = O.c_status(rec)
    if status["C"] != "valid":
        rec["decision"] = "control_failed"
        return "C_failed"
    c_rows = R.union_rows(ctx, body, h, real)
    rec["C_union"] = None if c_rows is None else int(c_rows.numel())
    # 2. FP8 producers: P_C (C's call, in-head buffers) and P_S (coarse codes only, provider padding round16(M))
    ctx.real.fill_(real)
    body.run(h)
    torch.cuda.synchronize()
    acc_c = body.acc.clone()
    qc = body.q.clone()
    ns = r16(m)
    qs = torch.zeros((ns, K), device="cuda", dtype=body.q.dtype)
    qs[:m] = body.q[:m]
    accS = torch.empty((V, ns), device="cuda", dtype=torch.bfloat16)
    fnS = lambda: torch._scaled_mm(
        body.bank.q,
        qs.t(),
        body.one,
        body.one,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
        out=accS,
    )
    fnS()
    torch.cuda.synchronize()
    accS_e = accS.clone()
    qs0 = qs.clone()
    rec["columns"] = dict(
        P_C=dict(physical=body.n, real_queries=real, logical=2 * m),
        P_S=dict(
            physical=ns,
            real_queries=real,
            logical=m,
            zero_padding_rows=ns - m,
            padding_zero=bool((qs.view(torch.uint8)[m:] == 0).all().item()),
        ),
        P_W=dict(physical=m, real_queries=real),
        P_B=dict(physical=m, real_queries=real),
    )
    # P_S premise diagnostic against exact FP64 of the decoded FP8 codes (unit scales)
    refS = torch.empty((V, m), dtype=torch.float64, device="cuda")
    abS = torch.empty_like(refS)
    qsd = qs[:m].float().double()
    qsa = qsd.abs()
    for lo in range(0, V, I.CHUNK):
        b8 = body.bank.q[lo : lo + I.CHUNK].float().double()
        refS[lo : lo + I.CHUNK] = b8 @ qsd.T
        abS[lo : lo + I.CHUNK] = b8.abs() @ qsa.T
    rec["P_S_premise"] = dict(
        zip(
            ("violations", "max_ratio"),
            premise_violations(accS_e[:, :m].T.contiguous(), refS, abS, g, True, real),
        )
    )
    rec["P_S_first_M_equals_P_C_coarse"] = bool(
        torch.equal(accS_e[:, :m].view(torch.int16), acc_c[:, :m].view(torch.int16))
    )
    del refS, abS, qsd, qsa
    fp8flip = lambda: body.q.view(torch.uint8).bitwise_xor_(0x80)
    fp8restore = lambda: body.q.copy_(qc)
    sflip = lambda: qs.view(torch.uint8).bitwise_xor_(0x80)
    srestore = lambda: qs.copy_(qs0)
    hflip = lambda: h.neg_()
    arms = dict(
        P_C=(
            lambda: torch._scaled_mm(
                body.bank.q,
                body.q.t(),
                body.one,
                body.one,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
                out=body.acc,
            ),
            body.acc,
            acc_c,
            -acc_c.float(),
            fp8flip,
            fp8restore,
            True,
        ),
        P_S=(fnS, accS, accS_e, -accS_e.float(), sflip, srestore, True),
    )
    oB = torch.empty((m, V), device="cuda", dtype=torch.bfloat16)
    fnB = lambda: torch.mm(h, ctx.W.t(), out=oB)
    fnB()
    torch.cuda.synchronize()
    oB_e = oB.clone()
    arms["P_B"] = (fnB, oB, oB_e, -oB_e.float(), hflip, hflip, True)
    ref, ab = exact_w(qw, h)
    max_clusters = {}
    sel = []
    rec["w_selection"] = sel
    wouts = {}
    for i, c in enumerate(W.grid()):
        pol = "f32" if c["c_dtype"] == "Float32" else "bf16"
        r = dict(index=i, name=W.cfg_name(c), policy=pol)
        sel.append(r)
        try:
            r["can_implement"] = bool(W.can_implement(mig, cutlass, c, V, m, K))
            if not r["can_implement"]:
                r["status"] = "unsupported"
                continue
            out = torch.empty((m, V), device="cuda", dtype=DTYPE[pol])
            (ca, cb, cc), r["layouts"] = w_operands(qw, h, out, fd, mig)
            nc = c["cluster_shape_mn"][0] * c["cluster_shape_mn"][1]
            if nc not in max_clusters:
                import cutlass.utils as CU

                max_clusters[nc] = CU.HardwareInfo().get_max_active_clusters(nc)
            k = W.make_kernel(mig, cutlass, c)
            import cuda.bindings.driver as cuda

            t0 = time.time()
            fn_c = cute.compile(
                k,
                ca,
                None,
                cb,
                cc,
                max_clusters[nc],
                cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
            r["compile_s"] = round(time.time() - t0, 3)
            r["max_active_clusters"] = max_clusters[nc]
            fn = lambda f=fn_c, a_=ca, b_=cb, c_=cc: f(
                a_, None, b_, c_, cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            )
            out.fill_(float("nan"))
            fn()
            torch.cuda.synchronize()
            r["finite_real"] = bool(torch.isfinite(out[:real]).all().item())
            r["premise_violations"], r["premise_max_ratio"] = premise_violations(
                out, ref, ab, g, pol == "bf16", real
            )
            if not (r["finite_real"] and r["premise_violations"] == 0):
                r["status"] = "invalid"
                continue
            gW, _ = P.graph_of(fn)
            r["select_us"] = float(P.timed(gW, None, SELECT_REPS))
            r["status"] = "valid"
            wouts[i] = (fn, out, gW)
        except Exception:
            r["status"] = "error"
            r["exception"] = traceback.format_exc()[-2500:]
        finally:
            save()
    best = select_best(sel)
    rec["w_selected"] = {
        pol: (None if b is None else sel[b]["name"]) for pol, b in best.items()
    }
    for i in list(wouts):
        if i not in best.values():
            del wouts[i]
    hn = h.double().norm(dim=1) * 1.000001 + 1e-30
    s_, wn_, we_, wc_ = wm[:, 0], wm[:, 1], wm[:, 2], wm[:, 3]
    p = refs["refine"]
    rec["w_enclosure"] = {}
    w_rows = {}
    for pol, b in best.items():
        if b is None:
            status[f"P_W:{pol}"] = "absent"
            continue
        fn, out, _ = wouts[b]
        fn()
        torch.cuda.synchronize()
        y_e = out.clone()
        lo, up = w_bounds(y_e, s_, wn_, we_, wc_, hn, g, pol == "bf16")
        enc, rows = enclosure(lo, up, p, real, canon)
        rec["w_enclosure"][pol] = enc
        del lo, up
        if enc["ok"]:
            w_rows[pol] = rows
            arms[f"P_W:{pol}"] = (fn, out, y_e, -y_e.float(), hflip, hflip, True)
        else:
            status[f"P_W:{pol}"] = "invalid"
    del ref, ab
    rec["producers"] = {}
    for a, (fn, out, expect, nexp, flip, restore, bitwise) in arms.items():
        r_, g_ = O.check_arm(
            "P_X" if a != "P_C" else "P_C",
            fn,
            out,
            expect,
            nexp,
            flip,
            restore,
            bitwise,
        )
        r_["arm"] = a
        rec["producers"][a] = r_
        status[a] = r_["status"]
        if g_ is not None:
            graphs[a] = g_
            outs[a] = (
                out,
                expect,
                lambda o, x: bool(
                    torch.equal(o.view(torch.int16), x.view(torch.int16))
                ),
                float("nan"),
            )
    # 5. R arms: unchanged refinement over C's union and each W union (identical prologue)
    for a, rows in [("R_C", c_rows)] + [
        (f"R_W:{pol}", r_) for pol, r_ in w_rows.items()
    ]:
        rr = dict()
        try:
            n = int(rows.numel())
            rows_d = rows.to(torch.int32).contiguous()

            def fnR(rows_d=rows_d, n=n):
                body.rows[:n].copy_(rows_d)
                body.count.fill_(n)
                return body.projection(h)

            body.err.zero_()
            oR = fnR().clone()
            torch.cuda.synchronize()
            rr.update(
                union=n,
                rows_ascending=bool((rows_d[1:] >= rows_d[:-1]).all().item())
                if n > 1
                else True,
                eager_ids_equal_canonical=bool(
                    torch.equal(oR.reshape(-1)[:real].long(), canon)
                ),
                err=int(body.err.item()),
            )
            gR, oRg = P.graph_of(fnR)
            oRg.fill_(-1)
            gR.replay()
            torch.cuda.synchronize()
            rr["graph_ids_equal_canonical"] = bool(
                torch.equal(oRg.reshape(-1)[:real].long(), canon)
            )
            rr["status"] = (
                "valid"
                if (
                    rr["eager_ids_equal_canonical"]
                    and rr["graph_ids_equal_canonical"]
                    and rr["err"] == 0
                )
                else "invalid"
            )
            if rr["status"] == "valid":
                graphs[a] = gR
                outs[a] = (
                    oRg,
                    canon,
                    lambda o, c: bool(torch.equal(o.reshape(-1)[:real].long(), c)),
                    -1,
                )
        except Exception:
            rr["status"] = "error"
            rr["exception"] = traceback.format_exc()[-2500:]
        rec.setdefault("refine", {})[a] = rr
        status[a] = rr["status"]
    del refs
    # 6. temporal validation, timing, temporal validation (run_orient's method), profiles
    ctx.real.fill_(real)
    live = [
        ("hidden", h, h.clone()),
        ("bf16_weight", ctx.W, ctx.W.clone()),
        ("int8_bank", qw, qw.clone()),
        ("int8_meta", wm, wm.clone()),
        ("fp8_bank", body.bank.q, body.bank.q.clone()),
        ("fp8_meta", body.bank.meta, body.bank.meta.clone()),
        ("C_row_factor", body.af, body.af.clone()),
        ("C_fp8_codes", body.q, qc),
        ("P_S_codes", qs, qs0),
        ("real", ctx.real, ctx.real.clone()),
    ]  # every immutable numerical input
    rec["temporal"] = dict(
        after_build=O.temporal_check("after_build", graphs, outs, live)
    )
    save()
    names = list(graphs)
    flush = res["_flush"]
    rec["timing"] = {cnd: {k: [] for k in names} for cnd in CONDS}
    for rr_ in range(P.ROUNDS):
        order = names[rr_ % len(names) :] + names[: rr_ % len(names)]
        for cnd in CONDS:
            for k in order:
                for _ in range(3):
                    graphs[k].replay()
                rec["timing"][cnd][k].append(
                    P.timed(graphs[k], flush if cnd == "l2perturb" else None, P.REPS)
                )
    rec["temporal"]["after_timing"] = O.temporal_check(
        "after_timing", graphs, outs, live
    )
    del live
    save()
    rec["profile"] = {}
    rec["profile_missing"] = {}
    for k in names:
        try:
            rec["profile"][k] = P.profile(graphs[k].replay, P.PROF_CALLS)
        except Exception:
            rec["profile_missing"][k] = traceback.format_exc()[-2000:]
    e = lambda t: t.numel() * t.element_size()
    rec["bytes"] = dict(
        int8_bank=e(qw),
        int8_meta=e(wm),
        fp8_bank=e(body.bank.q),
        C=body.storage_bytes(),
        P_W_out=dict(f32=V * m * 4, bf16=V * m * 2),
        P_S_out=e(accS),
        P_B_out=e(oB),
    )
    del graphs
    return None


def main(out):
    t0 = time.time()
    dev = torch.cuda.get_device_properties(0)
    res = dict(
        runner="run_w8.py",
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        failed=[],
        stop=None,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        uuid=str(getattr(dev, "uuid", None)),
        sms=dev.multi_processor_count,
        rounds=P.ROUNDS,
        reps=P.REPS,
        select_reps=SELECT_REPS,
        grid=[W.cfg_name(c) for c in W.grid()],
        cases={},
    )
    try:
        I.checkpoint(out, res)
        import cutlass, cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack as fd

        mig = W.load_example("pinned")
        import cutlass.utils.mixed_input_helpers as MH

        res["w_sources"] = {
            n: dict(file=f, sha256=hashlib.sha256(open(f, "rb").read()).hexdigest())
            for n, f in (
                ("example", mig.__file__),
                (
                    "host_utils",
                    sys.modules[
                        "blackwell.mixed_input_gemm.mixed_input_host_utils"
                    ].__file__,
                ),
                ("helper", MH.__file__),
                ("adapter", W.__file__),
                ("runner", __file__),
            )
        }
        res["cutlass_dsl"] = getattr(cutlass, "__version__", None)
        res["_flush"] = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
        res["perturbation_bytes"] = res["_flush"].numel()

        def save():
            flush = res.pop("_flush")
            res["seconds"] = time.time() - t0
            try:
                I.checkpoint(out, res)
            finally:
                res["_flush"] = flush

        ctxs, banks = {}, {}
        for case, model, file, shap, role in CASES:
            if model[0] not in ctxs:
                if model[0] == "gemma":
                    import gemma_c_adapter as GA

                    ctxs["gemma"] = GA.make_context(GEMMA_ASSET)
                else:
                    ctxs["qwen"] = R.Ctx4()
                c_ = ctxs[model[0]]
                t1 = time.time()
                banks[model[0]] = int8_bank(c_)
                res.setdefault("contexts", {})[model[0]] = dict(
                    weight_sha256=c_.w_sha,
                    fp8_bank_sha256=c_.bank_sha,
                    W_shape=list(c_.W.shape),
                    int8_bank_seconds=time.time() - t1,
                    int8_bank_sha256=dict(
                        q=hashlib.sha256(
                            banks[model[0]][0].cpu().numpy().tobytes()
                        ).hexdigest(),
                        meta=hashlib.sha256(
                            banks[model[0]][1].cpu().numpy().tobytes()
                        ).hexdigest(),
                    ),
                    modes=O.modes(),
                )
            ctx = ctxs[model[0]]
            rec, stop = O.record_case(
                res,
                case,
                lambda r: run_case(
                    ctx,
                    banks[model[0]],
                    mig,
                    cute,
                    cutlass,
                    fd,
                    case,
                    model,
                    file,
                    shap,
                    role,
                    res,
                    r,
                    save,
                ),
                save,
            )
            print(case, rec.get("status"), rec.get("w_selected"), flush=True)
            if stop:
                break
        res.pop("_flush", None)
        res["seconds"] = time.time() - t0
        I.checkpoint(out, res)
    except I.CheckpointError as e:
        res["stop"] = "checkpoint_failed"
        res["checkpoint_error"] = str(e)
    res.pop("_flush", None)
    if res.get("stop") == "checkpoint_failed":
        return 3
    if res.get("stop") == "C_failed":
        return 4
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
