import torch
import triton as tr

from flashinfer_certified_scores.gemma import bound_bind, cub_cutoff
from flashinfer_certified_gemma_wide.production.production_floor import (
    floor_select_k_groups,
)

from seed_derived import bound_with_nominees, refine_appended
from seed_histogram_kernel import seed_histogram_floor
from fused_suffix import fused_suffix
from seed_pack import append_residual, pack_nominees


NOMINEE_TIE_BREAK = 1


def build(bucket, penalty, need_i32, picks=2, *, fused=False):
    head = bucket.head
    producer = head.fh.a1p
    screening = producer.wj
    body, scores = screening.b, screening.ca
    vocab, width, hidden = body.v, body.m, body.d
    group, tile, tile_count, tile_pitch = body.qb, body.bv, body.nv, screening.nvp
    groups, programs = producer.nt_g, producer.g_prog
    k = producer.cert_k
    if (
        picks not in (1, 2)
        or (width not in (104, 112) or groups != 4)
        or (vocab, hidden, group, tile, tile_count, tile_pitch, k)
        != (262208, 3840, 32, 128, 2049, 2052, 64)
        or producer.world != 1
        or screening.mode != 0
        or not 147 <= programs <= 148
        or body is not scores.b
        or scores.n != 1
        or body.bd != 128
        or producer.fsel.cap != 1024
        or penalty is not body.pen_src
        or penalty is not producer.pen_v
        or penalty.data_ptr() != head.owners["zrow"].data_ptr()
        or penalty.stride() != (0, 1)
        or producer.pstride != 0
        or producer.temp_owner.data_ptr() != head.temp.data_ptr()
        or body.real.data_ptr() != head.real.data_ptr()
        or bucket.hidden.data_ptr() == producer.own.data_ptr()
        or screening.screen.__func__ is not bound_bind._screen_live
        or body.row.shape != (vocab, width)
        or body.row.dtype != torch.bfloat16
        or body.row.stride() != (width, 1)
        or body.best.shape != (width,)
        or body.best.dtype != torch.float32
        or not body.best.is_contiguous()
        or scores.sc.shape != (width, vocab)
        or scores.sc.dtype != torch.float32
        or scores.sc.stride() != (vocab, 1)
    ):
        raise ValueError("Incompatible Gemma seed experiment bindings")
    device = bucket.hidden.device
    offsets = torch.empty((width, tile_pitch, picks), device=device, dtype=torch.uint8)
    bitmap = torch.empty((groups, vocab // 32), device=device, dtype=torch.uint32)
    seed_rows = torch.empty(groups, device=device, dtype=torch.int32)
    residual_rows = torch.empty_like(seed_rows)
    bucket.seed_work_counts = (seed_rows, residual_rows)
    if fused:
        bucket.suffix_hits = torch.empty(width, device=device, dtype=torch.int32)
    work = producer.work_g.view(groups, vocab)
    # Nominee IDs affect refinement work even when the cutoff value is tied.
    workspace_bytes = int(
        producer.cub_tm.cub_topk_workspace_size(
            screening.thr_in,
            k,
            NOMINEE_TIE_BREAK,
        )
    )
    workspace = torch.empty(max(workspace_bytes, 1), device=device, dtype=torch.uint8)
    bucket.seed_work = work
    bucket.seed_nominee_offsets = offsets
    bucket.seed_tie_break = NOMINEE_TIE_BREAK
    limit = group * k * picks
    padded_groups, padded_width = tr.next_power_of_2(groups), tr.next_power_of_2(width)
    selector = producer.fsel

    def prefix():
        need_i32.zero_()
        body.err.zero_()
        producer.own.copy_(bucket.hidden)
        bound_bind.WP.query_norm[(width,)](
            producer.own,
            body.hmeta,
            hidden,
            tr.next_power_of_2(hidden),
            num_warps=4,
            enable_fp_fusion=False,
        )
        body.producer(producer.own)
        bound_with_nominees[(tile_count, groups)](
            body.y,
            body.wmeta,
            body.af,
            body.hmeta,
            body.lo,
            body.up,
            body.row,
            body.row,
            body.real,
            body.pen_src,
            body.pen_src.stride(0),
            body.temp_src,
            body.summ,
            screening.thr_in,
            offsets,
            bitmap,
            seed_rows,
            residual_rows,
            vocab,
            width,
            tile,
            group,
            False,
            tile_pitch,
            screening.mode,
            picks,
            num_warps=4,
            enable_fp_fusion=False,
        )
        producer.cub_tm.cub_topk(
            screening.thr_in,
            producer.cub_idx,
            producer.cub_vals,
            workspace,
            k,
            NOMINEE_TIE_BREAK,
        )
        pack_nominees[(tr.cdiv(limit, 128), groups)](
            producer.cub_idx,
            offsets,
            bitmap,
            work,
            seed_rows,
            body.real,
            body.err,
            vocab,
            tile_count,
            tile_pitch,
            tile,
            group,
            k,
            128,
            picks,
            num_warps=4,
        )
        cub_cutoff.refine_groups_direct_ps[(programs,)](
            body.w,
            producer.own,
            work,
            seed_rows,
            producer.pen_v,
            producer.pstride,
            scores.sc,
            scores.lengths,
            body.err,
            vocab,
            hidden,
            width,
            scores.n,
            64,
            body.bd,
            group,
            programs,
            groups,
            padded_groups,
            padded_width,
            num_warps=4,
            num_stages=cub_cutoff.STAGES_D6,
        )
        seed_histogram_floor[(width,)](
            scores.sc,
            seed_rows,
            producer.cub_vals,
            body.real,
            body.best,
            vocab,
            group,
            k,
            limit,
            256,
            16.0,
            num_warps=4,
            enable_fp_fusion=False,
        )
        append_residual[(tr.cdiv(vocab, 256),)](
            body.row,
            body.best,
            bitmap,
            work,
            seed_rows,
            residual_rows,
            body.real,
            vocab,
            width,
            256,
            group,
            groups,
            num_warps=4,
        )
        refine_appended[(programs,)](
            body.w,
            producer.own,
            work,
            residual_rows,
            seed_rows,
            producer.pen_v,
            producer.pstride,
            scores.sc,
            scores.lengths,
            body.err,
            vocab,
            hidden,
            width,
            scores.n,
            64,
            body.bd,
            group,
            programs,
            groups,
            padded_groups,
            padded_width,
            num_warps=4,
            num_stages=cub_cutoff.STAGES_D6,
        )
        if fused:
            b = bucket.buffers
            fused_suffix[(width,)](
                scores.sc,
                scores.lengths,
                body.best,
                body.real,
                work,
                selector.wsv,
                selector.wsi,
                b["sv"],
                b["si"],
                b["cert"],
                body.err,
                need_i32,
                bucket.suffix_hits,
                vocab,
                group,
                selector.cap,
                cub_cutoff.FS.BLK,
                vocab - 1,
                num_warps=4,
            )
            return None
        floor_select_k_groups[(width,)](
            scores.sc,
            scores.sc.stride(0),
            scores.lengths,
            body.best,
            body.real,
            work,
            selector.wsv,
            selector.wsi,
            producer.vs,
            producer.is_,
            None,
            vocab - 1,
            scores.sc.shape[1],
            vocab,
            group,
            KS=cub_cutoff.FS.KS,
            CAP=selector.cap,
            BLK=cub_cutoff.FS.BLK,
            num_warps=4,
        )
        return producer.vs, producer.is_

    return prefix
