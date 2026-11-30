// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// Length-bucket dict at 128-thread block granularity (4 warps). On Blackwell,
// 128-thread blocks outperform 512-thread blocks for these kernels; this
// variant runs the smaller-working-set lenbucket layout at that granularity.
#define WARPS_PER_BLOCK_MAX 4u
#define ONPAIR_LAUNCH_BOUNDS __launch_bounds__(128, 8)
#define onpair_shmem_4tpt_lenbucket onpair_shmem_4tpt_lenbucket_b128
#include "onpair_shmem_4tpt_lenbucket.cu"
