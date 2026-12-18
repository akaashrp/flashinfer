import ctypes as C

import common

SEED_RULE = {1: 16, 20: 64}
LIST_WIDTH = 6208  # union capacity at 32 rows, 64 modulo 192
LB_WIDTH = 32704  # capacity of the lower-bound ablation arm, 64 modulo 192


class Shape(C.Structure):
    _fields_ = [
        ("V", C.c_int),
        ("D", C.c_int),
        ("rows", C.c_int),
        ("K", C.c_int),
        ("seeds", C.c_int),
        ("gamma", C.c_float),
    ]


def padded(count):
    return count + (64 - count) % 192


def load(
    path,
    names=(
        "head_begin",
        "head_tiles",
        "head_list",
        "head_pack",
        "head_finish",
        "head_outside",
    ),
):
    lib = C.CDLL(str(path))
    for name in names:
        getattr(lib, name).restype = C.c_int
    return lib


class Head:
    def __init__(
        self,
        torch,
        lib,
        lt,
        probe,
        tactic,
        weight,
        bank,
        rows,
        k,
        rule="seed",
        mode="graph",
        list_width=LIST_WIDTH,
        seeds=None,
        refine="cublaslt",
        programs=96,
        block_d=64,
    ):
        self.torch, self.lib, self.lt, self.tactic = torch, lib, lt, tactic
        self.weight, self.k, self.rule, self.mode = weight, k, rule, mode
        vocab, dim = weight.shape
        self.hidden = torch.zeros(
            (rows, dim), dtype=torch.bfloat16, device=weight.device
        )
        self.rows, self.dim, self.vocab = rows, dim, vocab
        seeds = (seeds or SEED_RULE[k]) if rule == "seed" else 0
        unit = (2 * dim + 4) * 2.0**-24
        self.shape = Shape(vocab, dim, rows, k, seeds, unit / (1 - unit))
        self.seeds_per_row = seeds
        self.refine, self.programs, self.block_d = refine, programs, block_d
        self.triton = refine == "triton"
        if self.triton:
            if mode == "host" or rows != 32:
                raise ValueError(
                    "The refiner arm is one 32-query group with a device list"
                )
            import triton
            from gd6_kernels import refine_groups_direct_ps

            self.kernel, self.pow2 = refine_groups_direct_ps, triton.next_power_of_2
            self.seed_width = vocab if seeds else 0
            list_width = vocab
        else:
            self.seed_width = padded(rows * seeds) if seeds else 0
        self.list_width = list_width
        self.pen_capacity = rows * 2048
        self.projector = common.Projector(lt, probe, rows, dim)
        self.codes_t, self.wmeta = bank[0].T, bank[1]
        screen_rows = rows if rows > 16 else 32  # torch._int_mm needs more than 16 rows
        tiles = (vocab + 255) // 256
        device = weight.device
        new = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=device)
        self.ctl = new((4,), torch.int32)
        self.state = new((4,), torch.int32)
        self.codes = new((screen_rows, dim), torch.int8)
        self.q = new((rows, 4), torch.float32)
        self.dot = new((screen_rows, vocab), torch.int32)
        self.pen_rows = new((self.pen_capacity,), torch.int64)
        self.pen_tokens = new((self.pen_capacity,), torch.int64)
        self.pen_offsets = new((self.pen_capacity,), torch.float32)
        self.plane = new((rows, vocab), torch.float32)
        self.flagged = new((vocab,), torch.uint8)
        self.best_value = new((rows, tiles), torch.float32)
        self.best_column = new((rows, tiles), torch.int32)
        self.tile_high = new((rows, tiles), torch.float32)
        self.tile_low = new((rows, tiles), torch.float32)
        self.seed_ids = new((max(rows * seeds, 1),), torch.int64)
        score_type = torch.float32 if self.triton else torch.bfloat16
        self.seed_packed = new(
            (1 if self.triton else max(self.seed_width, 1), dim), torch.bfloat16
        )
        self.seed_scores = new((rows, max(self.seed_width, 1)), score_type)
        self.seeds32 = new((max(rows * seeds, 1),), torch.int32)
        self.ids32 = new((list_width if self.triton else 1,), torch.int32)
        self.lengths = new((rows,), torch.int32)
        self.error = new((1,), torch.int32)
        self.cutoff = new((rows,), torch.float32)
        self.ranks = new((vocab + 1,), torch.int16)
        self.tile_count = new((tiles,), torch.int32)
        self.bases = new((tiles,), torch.int32)
        self.ids = new((list_width,), torch.int64)
        self.packed = new((1 if self.triton else list_width, dim), torch.bfloat16)
        self.scores = new((rows, list_width), score_type)
        self.values = new((rows, k), torch.float32)
        self.tokens = new((rows, k), torch.int64)
        self.outside = new((1,), torch.int32)
        self.status = torch.zeros(4, dtype=torch.int32).pin_memory()
        self.ctl_host = torch.zeros(4, dtype=torch.int32).pin_memory()
        self.bound = None
        self.live = 0
        self.graph = None
        self.host_width = None
        self.host_scores = None

    def bind(self, hidden, live, index, offsets, limit=None):
        entries = offsets.numel()
        if entries > self.pen_capacity or not 0 < live <= self.rows:
            raise ValueError("Penalty list or live rows outside the buffers")
        self.hidden[: hidden.shape[0]].copy_(
            hidden
        )  # rows past the live count are never used
        if entries:
            self.pen_rows[:entries].copy_(index[:, 0])
            self.pen_tokens[:entries].copy_(index[:, 1])
            self.pen_offsets[:entries].copy_(offsets)
        want = (
            live,
            entries,
            self.list_width if limit is None else limit,
            live * self.seeds_per_row,
        )
        if want != self.bound:
            # Scalar fills queued on the stream: no host buffer to keep alive and no
            # synchronize (a decode step changes the entry count on every call, and waking
            # from a stream synchronize costs about 0.7 ms on this host).
            for at, value in enumerate(want):
                if self.bound is None or self.bound[at] != value:
                    self.ctl[at].fill_(value)
            self.bound = want
        self.live = live

    def _launch(self, name, *args):
        code = getattr(self.lib, name)(
            *args, C.c_void_p(self.torch.cuda.current_stream().cuda_stream)
        )
        if code:
            raise RuntimeError(f"{name}: CUDA launch status {code}")

    def steps(self):
        """The call as an ordered list of (name, launch) pairs, for timing stage by stage."""
        p = lambda tensor: C.c_void_p(tensor.data_ptr())
        s, torch = self.shape, self.torch
        pen = (
            p(self.pen_rows),
            p(self.pen_tokens),
            p(self.pen_offsets),
            self.pen_capacity,
        )

        def begin():
            self._launch(
                "head_begin",
                p(self.hidden),
                p(self.codes),
                p(self.q),
                *pen,
                p(self.ctl),
                p(self.plane),
                p(self.flagged),
                p(self.state),
                s,
            )

        def screen():
            torch._int_mm(self.codes, self.codes_t, out=self.dot)

        def tiles():
            self._launch(
                "head_tiles",
                p(self.dot),
                p(self.q),
                p(self.wmeta),
                p(self.plane),
                p(self.flagged),
                p(self.ctl),
                p(self.best_value),
                p(self.best_column),
                p(self.tile_high),
                p(self.tile_low),
                p(self.seed_ids),
                p(self.seeds32) if self.triton else None,
                p(self.weight),
                None if self.triton else p(self.seed_packed),
                self.seed_width,
                p(self.cutoff),
                p(self.state),
                s,
            )

        def refine(work, count, out):
            # The B200 call form with one 32-query group; N = 1 makes the penalty row the query.
            self.kernel[(self.programs,)](
                self.weight,
                self.hidden,
                work,
                count,
                self.plane,
                self.vocab,
                out,
                self.lengths,
                self.error,
                self.vocab,
                self.dim,
                self.rows,
                1,
                64,
                self.block_d,
                32,
                self.programs,
                1,
                1,
                self.pow2(self.rows),
                num_warps=4,
                num_stages=6,
            )

        def seed_projection():
            if self.triton:
                refine(self.seeds32, self.ctl[3:], self.seed_scores)
            else:
                self.projector.project(
                    torch,
                    self.seed_packed,
                    self.hidden,
                    self.tactic,
                    out=self.seed_scores,
                )

        def listing():
            self._launch(
                "head_list",
                p(self.seed_scores),
                self.seed_width,
                int(self.triton),
                p(self.seed_ids),
                p(self.dot),
                p(self.q),
                p(self.wmeta),
                p(self.plane),
                p(self.flagged),
                p(self.tile_high),
                p(self.ctl),
                p(self.cutoff),
                p(self.ranks),
                p(self.tile_count),
                p(self.bases),
                p(self.ids),
                p(self.ids32) if self.triton else None,
                self.list_width,
                p(self.state),
                s,
            )

        def pack():
            self._launch(
                "head_pack",
                p(self.weight),
                p(self.ids),
                p(self.packed),
                p(self.state),
                self.list_width,
                self.dim,
            )

        def list_projection():
            if self.triton:
                refine(self.ids32, self.state[:1], self.scores)
            else:
                self.projector.project(
                    torch, self.packed, self.hidden, self.tactic, out=self.scores
                )

        def finish():
            self._launch(
                "head_finish",
                p(self.scores),
                self.list_width,
                int(self.triton),
                p(self.ids),
                p(self.cutoff),
                *pen,
                p(self.ctl),
                p(self.plane),
                p(self.flagged),
                p(self.state),
                p(self.values),
                p(self.tokens),
                s,
            )

        def host_tail():
            # Ablation: the count comes back to the host and sets the projected width.
            count = int(self.state[0])
            width = min(padded(max(count, 1)), self.list_width)
            if width != self.host_width:
                self.host_width = width
                self.host_scores = torch.empty(
                    (self.rows, width), dtype=torch.bfloat16, device=self.hidden.device
                )
            self._launch(
                "head_pack",
                p(self.weight),
                p(self.ids),
                p(self.packed),
                p(self.state),
                width,
                self.dim,
            )
            self.projector.project(
                torch,
                self.packed[:width],
                self.hidden,
                self.tactic,
                out=self.host_scores,
            )
            self._launch(
                "head_finish",
                p(self.host_scores),
                width,
                0,
                p(self.ids),
                p(self.cutoff),
                *pen,
                p(self.ctl),
                p(self.plane),
                p(self.flagged),
                p(self.state),
                p(self.values),
                p(self.tokens),
                s,
            )

        def publish():
            self.status.copy_(self.state, non_blocking=True)

        chain = [
            ("encode_penalties", begin),
            ("int8_gemm", screen),
            ("tile_pass_seed_pack", tiles),
        ]
        if self.seeds_per_row:
            chain.append(("seed_projection", seed_projection))
        chain.append(("cutoff_union_list", listing))
        if self.mode == "host":
            chain.append(("readback_pack_projection_select", host_tail))
        else:
            if not self.triton:
                chain.append(("list_pack", pack))
            chain += [("list_projection", list_projection), ("select_clear", finish)]
        chain.append(("status_copy", publish))
        return chain

    def eager(self):
        for _, step in self.steps():
            step()

    def capture(self):
        """Record the call once. Buffers and the tactic layouts must exist before this."""
        torch = self.torch
        self.eager()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.eager()

    def __call__(self):
        if self.mode == "graph":
            self.graph.replay()
        else:
            self.eager()
        return self.values[: self.live], self.tokens[: self.live]

    def clean(self):
        """Whether the last call stayed on the device path. Call after synchronizing."""
        return int(self.status[1]) == 0

    def audit(self, native, expected, gold):
        """Compare the last call with the dense plane. Raises on any exactness failure.

        `native` is the dense BF16 plane on the live rows, `expected` the FP32 scores with
        penalties, `gold` the dense ordered (values, ids).
        """
        torch, live, k = self.torch, self.live, self.k
        torch.cuda.synchronize()
        count, flags, reach = (int(x) for x in self.status[:3])
        if flags or not k <= count <= self.list_width:
            raise ValueError(f"left the device path: count {count}, flags {flags}")
        self._launch(
            "head_outside",
            C.c_void_p(self.dot.data_ptr()),
            C.c_void_p(self.q.data_ptr()),
            C.c_void_p(self.wmeta.data_ptr()),
            C.c_void_p(native.data_ptr()),
            C.c_void_p(self.ctl.data_ptr()),
            C.c_void_p(self.outside.data_ptr()),
            self.shape,
        )
        if int(self.outside[0]):
            raise ValueError(
                f"{int(self.outside[0])} dense words outside the screen interval"
            )
        if int(self.plane.count_nonzero()) or int(self.flagged.count_nonzero()):
            raise ValueError("penalty plane not cleared after the call")
        words = lambda x: x.contiguous().view(
            torch.int16 if x.dtype == torch.bfloat16 else torch.int32
        )
        kth = gold[0][:, -1:]
        record = {
            "worklist_rows": count,
            "padded_rows": self.list_width,
            "bound_violations": 0,
            "largest_row_count_at_cutoff": reach,
        }
        cutoff = self.cutoff[:live, None]
        if self.seeds_per_row:
            n = self.seeds_per_row
            seeds = self.seed_ids[: live * n].view(live, n)
            ordered = seeds.sort(dim=1).values
            if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
                raise ValueError("repeated seed within a row")
            at = (torch.arange(live, device=seeds.device) * n)[:, None] + torch.arange(
                n, device=seeds.device
            )
            seed_raw = self.seed_scores[:live].gather(1, at)
            seed_want = (
                expected.gather(1, seeds) if self.triton else native.gather(1, seeds)
            )
            if not torch.equal(words(seed_raw), words(seed_want)):
                raise ValueError("seed projection changed score words")
            want = expected.gather(1, seeds).topk(k, dim=1).values[:, -1:].contiguous()
            if not torch.equal(
                cutoff.contiguous().view(torch.int32), want.view(torch.int32)
            ):
                raise ValueError("cutoff is not the K-th exact seed score")
            record.update(
                seed_rows=live * n,
                seed_padded_rows=self.seed_width,
                compared_seed_words=seed_raw.numel(),
                rows_at_true_cutoff=int((cutoff == kth).sum()),
            )
        if bool((cutoff > kth).any()):
            raise ValueError("cutoff above the true K-th score")
        ids = self.ids[:count]
        if (
            bool((ids[1:] <= ids[:-1]).any())
            or int(ids[0]) < 0
            or int(ids[-1]) >= self.vocab
        ):
            raise ValueError("worklist is not ascending and unique")
        scores = self.host_scores if self.mode == "host" else self.scores
        raw = scores[:live, :count]
        source = expected if self.triton else native
        drift = int((words(raw) != words(source.index_select(1, ids))).sum())
        if drift:
            raise ValueError(f"list projection changed {drift} live score words")
        if int(self.error[0]):
            raise ValueError("refiner reported a count outside the vocabulary")
        member = torch.zeros(self.vocab, dtype=torch.bool, device=ids.device)
        member[ids] = True
        lost = int(((expected >= kth) & ~member).sum())
        if lost:
            raise ValueError(f"worklist lost {lost} cutoff members")
        if not (
            torch.equal(
                self.values[:live].view(torch.int32),
                gold[0].contiguous().view(torch.int32),
            )
            and torch.equal(self.tokens[:live], gold[1])
        ):
            raise ValueError("ordered scores or ids differ from dense")
        record.update(
            compared_candidate_words=raw.numel(),
            worklist_sha256=__import__("harness").fingerprint(ids),
        )
        return record
