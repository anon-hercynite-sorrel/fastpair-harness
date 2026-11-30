// SPDX-License-Identifier: Apache-2.0
// Control: match the staging kernels' K=4, T=256, launch bound B=2.
// This remains a nonpersistent global-dictionary kernel.
#define WARPS_PER_BLOCK_MAX 8u
#define ONPAIR_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#define onpair_shmem_4tpt onpair_shmem_4tpt_review_t256b2
#include "onpair_shmem_4tpt.cu"
