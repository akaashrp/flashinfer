import torch
import triton

from local_group_topk import (
    expand_top_groups,
    group_maxima,
    expand_top_groups_width,
    group_maxima_width,
)


class LocalGroupedSelector:
    """Reuse the caller's exact top-k backend to select candidate groups."""

    def __init__(self, rows, vocab, device, slots=32, group_width=8):
        if (
            group_width not in (8, 16)
            or vocab % group_width
            or vocab // group_width < slots
            or slots != 32
        ):
            raise ValueError(
                "The grouped selector requires at least 32 complete groups of the declared width."
            )
        self.group_width = group_width
        self.rows = rows
        self.vocab = vocab
        self.slots = slots
        self.maxima = torch.empty(
            (rows, vocab // group_width), dtype=torch.float32, device=device
        )
        self.values = torch.empty((rows, slots), dtype=torch.float32, device=device)
        self.ids = torch.empty((rows, slots), dtype=torch.int64, device=device)

    def __call__(self, logits, penalties, select):
        shape = (self.rows, self.vocab)
        if (
            logits.shape != shape
            or logits.dtype != torch.bfloat16
            or not logits.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous canonical BF16 logits of the captured shape."
            )
        if (
            penalties.shape != shape
            or penalties.dtype != torch.float32
            or penalties.stride(1) != 1
        ):
            raise ValueError(
                "Expected FP32 penalties with contiguous vocabulary columns."
            )
        pitch = penalties.stride(0)
        if self.group_width == 8:
            group_maxima[(self.rows, triton.cdiv(self.vocab // 8, 128))](
                logits,
                penalties,
                self.maxima,
                self.vocab,
                pitch,
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            group_maxima_width[(self.rows, triton.cdiv(self.vocab // 16, 128))](
                logits,
                penalties,
                self.maxima,
                self.vocab,
                pitch,
                128,
                16,
                num_warps=4,
                enable_fp_fusion=False,
            )
        _, groups = select(self.maxima)
        if (
            groups.shape != self.ids.shape
            or groups.dtype != torch.int64
            or not groups.is_contiguous()
        ):
            raise ValueError("Expected contiguous int64 local group IDs.")
        if self.group_width == 8:
            expand_top_groups[(self.rows,)](
                logits,
                penalties,
                groups,
                self.values,
                self.ids,
                self.vocab,
                pitch,
                self.slots,
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            expand_top_groups_width[(self.rows,)](
                logits,
                penalties,
                groups,
                self.values,
                self.ids,
                self.vocab,
                pitch,
                self.slots,
                16,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return self.values, self.ids
