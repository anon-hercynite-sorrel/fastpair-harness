# FastPair benchmark harness

CUDA decode kernels and benchmark drivers for FastPair, a GPU decoder for
OnPair-compressed string columns. The harness is built on
[Vortex](https://github.com/vortex-data/vortex): it compresses string columns
into Vortex chunks, decodes them on the GPU, validates the decoded bytes
against the CPU decoder, and records per-kernel timings.

Related repositories:

- [fastpair-artifacts](https://github.com/anon-hercynite-sorrel/fastpair-artifacts):
  measurements and figures produced with this harness.
- [fastpair-sirius](https://github.com/anon-hercynite-sorrel/fastpair-sirius):
  integration of the FastPair decoder into the Sirius GPU SQL engine.

Build on the target GPU with the prerequisites listed in
[the benchmark instructions](benchmarks/onpair-bench/README.md):

```sh
cargo build --release --features cuda -p vortex-bench --bin onpair-chunk-bench
```

The first build downloads dependencies, including the nvCOMP SDK and the pinned
OnPair C++ reference. The FSST-12 encoder is vendored.

| Path | Contents |
|---|---|
| `vortex-cuda/kernels/src/` | CUDA decode kernels |
| `vortex-bench/src/onpair_bench.rs` | Compression, timing, validation, and result output |
| `benchmarks/onpair-bench/` | Python runner, dataset registry, and standalone benchmarks |
| `encodings/onpair/`, `encodings/onpair-sys/` | Vortex OnPair encoding and FFI bindings |
| `vendor/fsst-rs/` | FSST-12 encoder |

Upstream Vortex source, copyright notices, and licenses are retained; see
[LICENSE](LICENSE) and the notices in the individual source directories.
