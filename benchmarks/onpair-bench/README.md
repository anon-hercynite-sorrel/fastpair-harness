<!--
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->
# FastPair benchmark harness

This directory holds the drivers that measure GPU string decoding on OnPair-compressed
Vortex columns.

- `run.py` materializes string columns from the dataset registry in `columns.py`,
  compresses each sampled column into Vortex chunks with OnPair (or FSST-12), checks the
  string round trip, and optionally times every applicable CUDA decode kernel on the
  stored chunks. With `--gpu-validate`, the decoded bytes of every kernel are copied back
  and compared with the CPU reference decode.
- The `.cu` files are standalone CUDA programs for measurements outside the main driver:
  hardware and software nvCOMP baselines, FSST decoding, output-offset strategies, batched
  decode, and decode followed by a scan.

Measurements and figures produced with this harness are published in
[fastpair-artifacts](https://github.com/anon-hercynite-sorrel/fastpair-artifacts).

## Prerequisites

Build on the target NVIDIA GPU: the kernels use `-arch=native`.

- CUDA Toolkit 12.8 or newer and a compatible driver. The hardware Decompression
  Engine (DE) baseline requires Blackwell.
- C++20 compiler, CMake 3.21 or newer, and libclang for bindgen.
- Rust, pinned by `rust-toolchain.toml`; rustup installs the requested toolchain.
- Python 3.11 or newer and `uv`. Alternatively, install `pyarrow>=15` for plain Python.
- Network access for the first build and dataset downloads. Cargo fetches its
  dependencies, the CUDA build downloads nvCOMP 5.1.0.21, and CMake fetches the
  pinned OnPair C++ reference. FSST-12 is vendored.

If libclang cannot be found, set `LIBCLANG_PATH` to its library directory.

## Run one column

From the repository root:

```sh
cd benchmarks/onpair-bench
ONPAIR_FAST=1 uv run python run.py \
    --datasets loghub-windows --columns line \
    --bits 12 --chunk-mb 1000 --sample-bytes 1000000000 \
    --gpu-decode --gpu-validate --gpu-iters 100 --jobs 1 \
    --gpu-kernels packed-grid
```

`run.py` builds the Rust `onpair-chunk-bench` binary with CUDA support, materializes the
Loghub Windows log column, compresses a 1 GB sample with a 12-bit OnPair dictionary into
one 1000 MiB chunk, and times every kernel in the `packed-grid` preset over 100
iterations with byte validation. For a shorter smoke test, use `--gpu-kernels production`.

`ONPAIR_FAST=1` skips the reference OnPair GPU kernel and the nvCOMP Zstd comparison.
Unset it to include those measurements.

## Configuration

```sh
uv run python run.py --list    # registered dataset/column pairs
uv run python run.py --help
```

| Flag | Meaning |
|---|---|
| `--datasets`, `--columns` | Comma-separated filters (AND-ed). Select both to bound a run; the registry is large. |
| `--bits` | OnPair dictionary code width; default `12,16`. |
| `--chunk-mb` | Per-chunk uncompressed budget in MiB (2²⁰ bytes); default `1,10,100,1000`. |
| `--sample-bytes` | Bytes sampled from each column; default 1,000,000,000. Rows are never split. |
| `--threshold` | OnPair dynamic frequency threshold; default `0.2`. |
| `--codec` | `onpair` (default) or `fsst12`. FSST-12 ignores `--bits`/`--threshold`, is GPU-only, and implies `--gpu-decode --gpu-validate`. |
| `--gpu-decode` | Time CUDA kernel-only decode for every applicable kernel. |
| `--gpu-iters` | Timed iterations per kernel; default 10. Use at least 100 for throughput measurements. |
| `--gpu-validate` | Compare every kernel's output bytes with the CPU decode. |
| `--gpu-kernels` | Comma-separated kernel allowlist, or a preset (see below). |
| `--reuse-vortex-summary` | Re-time GPU decode from the exact Vortex files named by a prior `summary.json` (also `ONPAIR_REUSE_VORTEX_SUMMARY`), so a second pass, for example under a different clock setting, reads byte-identical input. |
| `--jobs` | Columns processed concurrently; default all cores. `--jobs 1` avoids concurrent benchmark cells. |
| `--allow-missing-inputs` | Skip requested columns whose source is unavailable instead of failing. |
| `--clean` | Remove generated benchmark output; source caches remain. |

Kernel presets:

| Preset | Kernels |
|---|---|
| `production` | The deployable kernels only, including every kernel the automatic selector can pick. |
| `packed-grid` | Every production kernel plus the generated packed-length parameter grid (tokens per thread, threads per block, launch-bound blocks per SM, high-plane hoisting). |
| `tpt-matched` | Controlled comparison of the split-read and packed decoders at matched tokens per thread. |
| `packed-s` | The staging variants, their baselines, and every production kernel. |

OnPair training uses `Column.training_seed`, normally `ONPAIR_TRAINING_SEED = 20260819`
in `columns.py`; a nonzero seed makes dictionary training deterministic and appears as
`_seed<N>` in the cell directory name. The separate `ONPAIR_SHUFFLE_SEED` environment
variable controls the order of kernel measurements; it does not seed dictionary training.

## Data

[`columns.py`](columns.py) records every dataset's URL, revision, columns, and generation
parameters: TPC-H and TPC-DS (generated locally), ClickBench `hits`, FineWeb, FineWeb2
Mandarin, Wikipedia, Public BI, Loghub system logs, CodeParrot, CodeSearchNet, the FSST
dbtext corpus, Amazon Reviews 2023 categories, GH Archive, and a synthetic URL generator.
`run.py` downloads or generates the selected inputs into `vortex-bench/data/`. Source
corpora are not included in this repository. Large remote sources are streamed (HTTP
range requests for parquet, streamed gzip/tar for JSON lines and logs) up to a byte cap,
and each streamed cache records a manifest with its source identity and byte counts.

For HuggingFace downloads, set `HF_TOKEN` if authentication or higher rate limits are
needed. To reuse a local parquet source, set `ONPAIR_LOCAL_<DATASET>` using underscores
for hyphens, for example `ONPAIR_LOCAL_CLICKBENCH`.

The Loghub Windows column is streamed from Zenodo. If that download fails, set
`ONPAIR_LOGHUB_WINDOWS_ARCHIVE=/absolute/path/Windows.tar.gz` to a complete local copy of
the original archive. `run.py` verifies the archive against its published MD5
(`LOGHUB_WINDOWS_ARCHIVE_MD5` in `columns.py`) before use and applies the same line
normalization and sample cap as the streamed path. This differs from an
`ONPAIR_LOCAL_LOGHUB_WINDOWS` parquet override, which is used unchecked.

Missing requested inputs fail the run by default.

## Outputs

Results are written to `vortex-bench/data/onpair-bench/` relative to the repository
root. A later invocation replaces them.

- `summary.json`: one record per (column, bits, chunk, threshold) cell.
- `summary.md`, `summary_pivot.md`, `SUMMARY.md`: the per-cell table, the compression
  ratio per column across parameter combinations, and a consolidated report.

Each `summary.json` cell holds the run settings, sample and compressed sizes, round-trip
verification, and, with `--gpu-decode`, a `gpu` object:

- `gpu.kernels`: one entry per kernel, with its configuration, role, applicability,
  verification result, and `decode_ns_iters`, the raw per-iteration decode times in
  nanoseconds.
- `gpu.auto_kernel`: the kernel the automatic selector picks from the dictionary
  statistics (`frac_le8`, `dict_mean_len`, `dict_max_len`, `dict_entries_max`).
- `gpu.best_kernel`: the fastest verified production kernel.
- `gpu.decoded_bytes`: the decoded output size per iteration.
- `gpu.nvcomp_zstd_hw`, `gpu.nvcomp_zstd`: the nvCOMP Zstd baseline (absent with
  `ONPAIR_FAST=1`).

A decode rate is `decoded_bytes` divided by the minimum of a kernel's
`decode_ns_iters`. For a comparison across a configuration grid, take the fastest
applicable, verified entry in `gpu.kernels`. Check the exit status and the validation
results before using a rate.

### Zstd baseline

Without `ONPAIR_FAST`, each GPU cell also compresses the same sampled rows with nvCOMP
Zstd, framing every string with a u32 length prefix and grouping 2048 values per frame.
It times decompression on the hardware Decompression Engine at level -10 and on the
default backend at levels -10, 1 and 3; `NVCOMP_ZSTD_LEVELS` overrides the default-backend
levels as a comma-separated list. Every Zstd result is checked byte-for-byte against the
input.

## Standalone benchmarks

The source headers give build commands, input formats, and arguments. Run them from this
directory so relative includes resolve. Each program validates its output byte-exact
and prints one JSON object on stdout. Use the same sampled column bytes when comparing
codecs.

| Source | Measurement |
|---|---|
| `nvcomp_hw_bench.cu` | nvCOMP Deflate, LZ4 and Snappy decompression on the hardware Decompression Engine, swept over chunk sizes. |
| `nvcomp_sw_bench.cu` | nvCOMP gANS and Bitcomp decompression on the SM (CUDA) backend, with the same protocol as the DE benchmark. |
| `fsst_scan.cu` | FSST decoding: a thread-per-string decoder against the staged-output decode pattern applied to FSST. |
| `op_gpu_regen.cu` | Regenerating per-batch output offsets on the GPU from the compressed codes, then decoding, against decoding with stored offsets. |
| `op1_row_decode.cu` | Row-partitioned decoding from the stored per-row code offsets, generating the output row offsets on the device. |
| `op1_selective_decode.cu` | Row-partitioned decoding of only the rows that survive a seeded selection, including the compaction cost. |
| `batch_decode.cu` | Decoding many small row groups with separate dictionaries: sequential launches, streams, a CUDA graph, and one multi-dictionary launch. |
| `e2e_scan.cu` | Decode, an on-device substring scan, decode followed by scan, host-to-device copies of compressed and decompressed bytes, and CPU decode. |
| `offsets_tradeoff.cu` | Offset-metadata strategies and materialization paths for `URL LIKE '%google%'` under synthetic filter selectivities. |

`dump_columns.py` writes the raw bytes of a column, optionally as u32-length-prefixed
records, for the nvCOMP benchmarks; these are the same bytes OnPair decodes. The other
inputs are written by `onpair-chunk-bench` when an environment variable is set during a
`run.py` invocation:

| Variable | Dump | Consumers |
|---|---|---|
| `ONPAIR_DUMP_E2E=<file>` | `E2E1`: codes, lengths, padded dictionary | `e2e_scan.cu`, `op_gpu_regen.cu` |
| `ONPAIR_DUMP_OP1=<file>` | `OP11`: adds per-row code offsets | `op1_row_decode.cu`, `op1_selective_decode.cu`, `offsets_tradeoff.cu` |
| `ONPAIR_DUMP_BATCH=<file>` | `RGB1` records, one per row group | `batch_decode.cu` |

For example, to produce an `E2E1` dump for a single cell:

```sh
ONPAIR_DUMP_E2E=/tmp/column.e2ebin ONPAIR_FAST=1 uv run python run.py \
    --datasets clickbench --columns URL --bits 16 --chunk-mb 1000 \
    --sample-bytes 1000000000 --gpu-decode --gpu-validate --jobs 1 \
    --gpu-kernels production
```

The FSST input for `fsst_scan.cu` is written by the `vortex_fsst_real_data` benchmark in
`vortex-cuda` when `FSST_DUMP` is set.
