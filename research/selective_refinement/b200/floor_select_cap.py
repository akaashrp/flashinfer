import torch
import floor_select as FS


class FloorSelectCap:
    def __init__(self, m, device, cap):
        if cap not in (256, 512):
            raise ValueError(
                f"capacity {cap} is outside the reviewed control (256 / 512)"
            )
        self.m, self.cap = m, int(cap)
        self.wsv = torch.empty(m * self.cap, device=device, dtype=torch.float32)
        self.wsi = torch.empty(m * self.cap, device=device, dtype=torch.int32)
        self.ovf = torch.zeros(m, device=device, dtype=torch.int32)

    def __call__(self, sc, lengths, best, real, rows, v, vals, ids):
        FS.floor_select_k[(self.m,)](
            sc,
            sc.stride(0),
            lengths,
            best,
            real,
            rows,
            self.wsv,
            self.wsi,
            vals,
            ids,
            self.ovf,
            v - 1,
            sc.shape[1],
            KS=FS.KS,
            CAP=self.cap,
            BLK=FS.BLK,
            num_warps=4,
        )
        return vals, ids
