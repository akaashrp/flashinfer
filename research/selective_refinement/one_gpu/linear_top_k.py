from dataclasses import dataclass
from hashlib import sha256
from statistics import median
from time import perf_counter_ns


ROLES = ("selected", "grouped_bf16", "signed_deepselect", "dense_flashinfer")
K = 20


@dataclass(frozen=True)
class PaidLinearTopK:
    context: object
    modules: dict
    weights: object
    dense_project: object
    grouped_project: object
    prepare: object
    top_k: object
    signed: object

    def __call__(self, role):
        c = self.context
        owned = self.modules["OWN"]
        publisher = owned.publish_owned
        tail = c.tail.get(
            {
                "selected": "P5W",
                "grouped_bf16": "G16W",
                "signed_deepselect": "DS64",
            }.get(role)
        )
        if role == "dense_flashinfer":
            self.modules["PF"].publish_dense(
                c.pen_src,
                c.pen_d,
                c.temp_src,
                c.temp,
                c.tks_src,
                c.tks,
                c.tps_src,
                c.tps,
                c.real,
                c.r,
            )
            self.dense_project(c.hid, self.weights, c.yc)
            adjusted = self.prepare(c.ga["ext"](c.yc), c.pen_d, c.temp)
            values, ids = self.top_k(adjusted, K, sorted=True, deterministic=True)
            return values[: c.r].clone(), ids[: c.r].clone()
        if tail is None:
            raise ValueError(f"Unknown linear top-k role {role}")
        publisher(
            c.pen_src,
            c.pen_v,
            c.temp_src,
            c.temp,
            c.tks_src,
            c.tks,
            c.tps_src,
            c.tps,
            c.real,
            c.r,
            0,
            1,
            "cyc128",
        )
        wide = self.modules["NHW"]
        if role == "selected":
            wide.p5_wide(
                c.P5,
                c.hid,
                c.pen_v,
                c.temp,
                c.tks,
                c.tps,
                c.keys,
                tail,
                c.y_fb,
                c.pen_src,
                c.gemm_fb,
                None,
                None,
                None,
                None,
            )
        elif role == "signed_deepselect":
            self.grouped_project(c.hid, self.weights, self.signed.owner)
            self.signed.select(c.pen_v, c.real, c.r, c.temp, c.pen_src)
        else:
            self.grouped_project(c.hid, self.weights, c.y)
            wide.g16_wide(
                c.G16,
                c.y,
                c.pen_v,
                c.temp,
                c.tks,
                c.tps,
                c.keys,
                tail,
                c.real,
                c.pen_src,
                None,
                None,
                None,
                None,
            )
        return tail.v20[: c.r].clone(), tail.i20[: c.r].clone()


def verify_graphs(kernels, require):
    prohibited = (
        "samplingfrom",
        "samplingkernel",
        "samplefrom",
        "softmax",
        "philox",
        "multimem",
        "nccl",
    )
    for role, names in kernels.items():
        lower = [name.lower() for name in names]
        require(
            not any(any(term in name for term in prohibited) for name in lower),
            f"{role} reached sampler or transport",
        )
        if role == "dense_flashinfer":
            require(
                any("filteredtopkunifiedkernel" in name for name in lower),
                "Paid deterministic FilteredTopK kernel absent",
            )
            require(
                any("nvjet" in name or "gemm" in name for name in lower),
                "Dense BF16 projection absent",
            )
            continue
        require(
            any("merge_pairs_filtered" in name for name in lower)
            and any("strict_extract20_filtered" in name for name in lower),
            f"{role} missing paid extraction",
        )
        if role == "signed_deepselect":
            require(
                sum("topkselectkernelbf16normal" in name for name in lower) == 1
                and sum("signed_packet" in name for name in lower) == 1,
                "Paid Signed e20 selector or certificate absent",
            )
            project = lambda names: [
                name for name in names if "sm100_bf16_gemm_impl" in name
            ]
            require(
                project(names) and project(names) == project(kernels["grouped_bf16"]),
                "Signed and grouped projection tactics differ",
            )
        elif role == "grouped_bf16":
            require(
                any("sm100_bf16_gemm_impl" in name for name in lower),
                "Paid grouped BF16 projection absent",
            )
        else:
            require(
                any("refine_groups_direct_ps" in name for name in lower),
                "Paid BF16 refiner absent",
            )


def force_recovery(force, live):
    if not 0 < live <= force.numel():
        raise ValueError("Invalid live recovery extent")
    force[0] = 1
    has_padding = live < force.numel()
    if has_padding:
        force[live] = 1
    return has_padding


def run(torch, c, plan, off, capture, raw_kernels, orders, require, update):
    for role, tail in c.tail.items():
        is_selected = role == "P5W"
        plan.modules["CFB"].warm(
            lambda tail=tail, selected=is_selected: tail.dense_body(
                c.y_fb
                if selected
                else plan.signed.owner
                if tail is plan.signed.tail
                else c.y,
                c.pen_src,
                c.temp,
                c.real,
                c.gemm_fb if selected else None,
            )
        )
    graphs = {role: capture(lambda role=role: plan(role)) for role in ROLES}
    all_outputs = [out for _, pair in graphs.values() for out in pair]
    graph_storages = {tensor.untyped_storage().data_ptr() for tensor in all_outputs}
    tail_storages = {
        tensor.untyped_storage().data_ptr()
        for tail in c.tail.values()
        for tensor in (tail.v20, tail.i20)
    }
    require(
        len(graph_storages) == len(all_outputs)
        and graph_storages.isdisjoint(tail_storages),
        "Aliased top-k output owners",
    )
    for _, (values, ids) in graphs.values():
        require(
            values.shape == ids.shape == (c.r, K)
            and values.dtype == torch.float32
            and ids.dtype == torch.int64,
            "Wrong score-ID output ABI",
        )
    kernels = {role: raw_kernels(graph) for role, (graph, _) in graphs.items()}
    verify_graphs(kernels, require)
    update(
        dict(
            graph_kernels=kernels,
            output_owner="distinct graph-owned storage per role and output",
        )
    )

    def exact(pair, reference, role):
        values, ids = pair
        gold_v, gold_i = reference
        require(
            torch.equal(values.view(torch.int32), gold_v.view(torch.int32))
            and torch.equal(ids, gold_i),
            f"{role}: live ordered score bits or IDs differ",
        )

    dense = "dense_flashinfer"
    tails = {
        "selected": c.tail["P5W"],
        "grouped_bf16": c.tail["G16W"],
        "signed_deepselect": plan.signed.tail,
    }
    offset = off.clone()

    def gate(forced):
        graph, reference = graphs[dense]
        graph.replay()
        torch.cuda.synchronize()
        require(bool(torch.isfinite(reference[0]).all()), "Nonfinite dense reference")
        evidence = {}
        for role, tail in tails.items():
            tail.force.zero_()
            tail.dense_calls.zero_()
            tail.v20.fill_(float("nan"))
            tail.i20.fill_(-1)
            if forced:
                force_recovery(tail.force, c.r)
                if role == "selected":
                    c.y_fb.fill_(float("nan"))
                if role == "signed_deepselect":
                    plan.signed.owner.fill_(float("nan"))
            graph, pair = graphs[role]
            graph.replay()
            torch.cuda.synchronize()
            exact(pair, reference, role)
            fixed = tail.fix.nonzero().flatten().tolist()
            require(
                fixed == ([0] if forced else [])
                and int(tail.dense_calls) == int(forced),
                f"{role}: wrong live or padding recovery: {fixed}",
            )
            if forced and role == "selected":
                require(
                    bool(torch.isfinite(c.y_fb[0]).all()),
                    "Stale dense fallback projection",
                )
            tail.force.zero_()
            evidence[role] = dict(
                fixed_rows=fixed, dense_calls=int(tail.dense_calls), pairs=c.r * K
            )
            if role == "signed_deepselect":
                rejected = plan.signed.reject.nonzero().flatten().tolist()
                require(rejected == fixed, f"Signed reject/repair mismatch: {rejected}")
                evidence[role]["rejected_rows"] = rejected
        require(torch.equal(off, offset), "Linear top-k changed the sampler offset")
        return evidence

    before = dict(
        natural=gate(False),
        forced_live=gate(True),
        restored=gate(False),
        padding_marker_exercised=c.r < c.m,
    )
    update(dict(before_timing=before))
    gold = tuple(tensor.clone() for tensor in graphs[dense][1])
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    torch.cuda.synchronize()
    samples = []
    for block, order in enumerate(orders):
        rows = []
        for rep in range(3):
            pair = {}
            for index in order:
                role = ROLES[index]
                graph, output = graphs[role]
                entered = perf_counter_ns()
                start.record()
                graph.replay()
                end.record()
                torch.cuda.synchronize()
                returned = perf_counter_ns()
                exact(output, gold, role)
                if role in tails:
                    require(
                        not bool(tails[role].need), f"{role}: natural timing recovered"
                    )
                pair[role] = dict(
                    caller_us=(returned - entered) / 1000,
                    replay_event_us=start.elapsed_time(end) * 1000,
                )
            rows.append(
                dict(
                    block=block,
                    rep=rep,
                    order=[ROLES[index] for index in order],
                    arms=pair,
                )
            )
        samples.extend(rows)
    controls = ROLES[1:]
    savings = {
        control: {
            clock: median(
                row["arms"][control][clock] - row["arms"]["selected"][clock]
                for row in samples
            )
            for clock in ("caller_us", "replay_event_us")
        }
        for control in controls
    }
    pin = lambda tensor: sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()
    update(
        dict(
            samples=samples,
            paired_selective_savings_us=savings,
            after_timing=gate(False),
            score_id_sha256=[pin(tensor) for tensor in gold],
            roles=ROLES,
            boundary="publication and projection through synchronized owned top-k pairs",
            scores="FP32 additive-adjusted canonical BF16 projection scores",
            k=K,
            draws=0,
            physical=[c.m, c.yc.shape[1]],
            live=c.r,
            seq=c.seq,
        )
    )
