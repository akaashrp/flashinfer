# Selective refinement research kernels

Reference copies of the research kernels behind the selective refinement results that
`flashinfer/experimental/selective_refinement` does not contain. This branch is a work-in-progress
reference for a follow-up to #11047. Nothing here is imported, built or tested by FlashInfer.

The files are the research versions with run-specific paths and notes removed. They import each
other by bare module name, and several import modules that are not in this folder, so they do not
run as they are.

| Folder | Content |
| --- | --- |
| `b200/` | Triton kernels and head classes of the B200 head, including the two-GPU and four-GPU versions |
| `b200_screen/` | Compile wrapper of the INT8 x BF16 screen GEMM, the row factor, the E4M3 screen and the fallback inside a CUDA graph |
| `one_gpu/` | The one-GPU head that is closest to #11047 |
| `seed_pass/` | The seed pass used for wide Gemma3-12B batches |
| `gemma_full_head/` | The full BF16 head of the Gemma3-12B comparisons |
| `dgx_spark/` | The SM121 head in CUDA C++ and its CuTe DSL screen |

## B200 head, by stage

| Stage | Kernel or class | File |
| --- | --- | --- |
| INT8 weights, per-row scale, residual norm | `W16Head`, `WProducer` | `b200/heads_cs.py` |
| Row factor | `cached_row_factor` | `b200_screen/factored.py` |
| Hidden-state norm | `query_norm` | `b200/heads_cs.py` |
| Screen GEMM compile and operands | `compile_config`, `w_operands` | `b200_screen/w8_kernel.py`, `b200_screen/run_w8.py` |
| Score intervals and the largest lower limit per tile | `bound_w16_thr_ps`, `bound_w16_thr_ps_live` | `b200/pen_stride_k.py`, `b200/pen_stride_k_live.py` |
| Cutoff, the k-th largest lower limit | `kth_cutoff_reset` | `b200/exact_kernels.py`, `b200/exact_kernels_xch.py` |
| List of 64-row tiles to rescore | `select_rows_tiles_xmax` | `b200/gt_kernels.py`, `b200/exact_heads_gt.py` |
| BF16 rescoring in 32-query groups | `refine_groups_direct_ps` | `b200/gd6_kernels.py` |
| Top-k of the rescored rows | `floor_select_k`, `floor_select_k_groups` | `b200/floor_select.py`, `b200/floor_select_cap.py`, `b200/gt_kernels.py` |
| Ordered output | `strict_extract20`, `merge_pairs_filtered` | `b200/strict_k20.py`, `one_gpu/native_filtered.py`, `b200/native_boundary.py` |
| Head classes | `PkExact`, `PkExactDirect6` | `b200/exact_heads.py`, `b200/exact_heads_xch.py` |
| Two-GPU and four-GPU exchange of the cutoff and the owned rows | `select_rows_tiles_xred`, `publish_owned`, `TOwn`, `GTOwn` | `b200/own_tp4.py`, `b200/own_heads.py`, `b200/exact_kernels_xch.py`, `b200/tp2_topk_heads.py` |
| Full BF16 head with a grouped top-k | `FkOwn`, `LocalGroupedSelector`, `group_maxima`, `expand_top_groups` | `b200/grouped_full16.py`, `b200/group_local_owner.py`, `b200/local_group_topk.py` |
| Fallback inside a CUDA graph | `run_if` | `b200_screen/cond_fallback.py` |
| E4M3 screen | `CuteHead`, `RingHead` | `b200_screen/e4m3_producers.py` |

## Other folders

`one_gpu/native_heads_wide.py` (`p5_wide`) assembles the one-GPU head from the kernels above, and
`one_gpu/linear_top_k.py` wraps it.

`seed_pass/` holds `seed_histogram_floor`, `pack_nominees`, `bound_with_nominees` and
`refine_appended`, and `seed_arm.py` builds the head that uses them.

`gemma_full_head/fk_direct_head.py` (`FkHeadDirect`) runs a full BF16 projection and
`flashinfer.topk.topk_clusters_exact` over every logit.

`dgx_spark/head.cu` is the SM121 head with six launch functions (`head_begin`, `head_tiles`,
`head_list`, `head_pack`, `head_finish`, `head_outside`), and `arm.py` loads it with `ctypes`.
`screen_k20.cu` is the screen for top-k 20, `cute_screen.py` is the CuTe DSL screen, `fused.cu`
holds the kernels that run after it, and `b200_glue.cu` is the input and output code around the B200 Triton
kernels on GB10, where the screen is `torch._int_mm`.

## Not included

- The screen GEMM itself. It is the CuTe DSL mixed-input GEMM example of CUTLASS, and
  `flashinfer/experimental/selective_refinement/screen_sm100.py` is the adapted copy.
- The SGLang plugin and the table that chooses a head per batch width.
- The DeepSelect and FlashSampling comparison arms.
- Saved decode batches and launch scripts.
