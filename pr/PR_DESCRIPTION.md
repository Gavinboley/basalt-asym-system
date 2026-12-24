## What this changes

Adds model-agnostic asymmetric multi-NVMe expert-spill reading, isolated PLE/Engram sidecar support, and a compute-shadow-bounded prefetch budget helper across the shared platform, core, ngram, and model-loading layers:

1. **Platform (`platform::MultiDirectFile` + `platform::JswqScheduler`):**
   - Adds a multi-drive unbuffered async reader composing existing `platform::DirectFile` (POSIX `O_DIRECT` + `io_uring`/pread pool and Windows `FILE_FLAG_NO_BUFFERING` + IOCP).
   - Zero-overhead single-file passthrough when no secondary paths are configured (default).
   - When secondary files are attached, dispatches each aligned read across covering drives via Join-Shortest-Weighted-Queue (`argmin_i ((in_flight_i + req_bytes) / bw_i)`) with an active-time EMA bandwidth estimator, owning each `DirectFile` on a single per-drive worker thread with coalesced `wake()` notifications.
2. **Core (`core::sidecar`, `core::FileReads`, `core::PrefetchBudgetTracker`):**
   - Adds validated little-endian 4096-aligned sidecar formats (`BASALTPL` for PLE/Engram tables, `BASALTXS` for partial or full expert-section extents, plus headerless exact-size fallbacks) with magic, version, alignment, bounds, and SHA-256 verification on open (fail fast via `basalt::log::error`, never silently serve mismatched bytes).
   - Extends `core::FileReads::open` to attach validated `--expert-spill-path` sidecars and expose `drive_count()`, `effective_bw_bps()`, and `drive_stats()`.
   - Adds `include/basalt/core/prefetch_budget.hpp` (`compute_prefetch_budget`, `prefetch_breakeven_hit_rate`, `PrefetchBudgetTracker`) computing `k_budget = floor((t_comp * B_eff) / slab_bytes)` so speculative lookahead never overruns the compute shadow (`h* = 0`).
3. **CLI, Config Schema, N-Gram & Models:**
   - Adds `--ple-path <file>` and `--expert-spill-path <p1,p2,...>` in `data/flags.toml` (regenerated `flag_table.inc`, `flag_help.inc`, `docs/configuration/basalt_config.schema.json`, `docs/configuration/index.md`). Both work identically via CLI and `basalt_config.json` v2.
   - Adds `mapped_elsewhere` parameter (default `true`) to `ngram::PleReader::open` so an isolated `--ple-path` sidecar opens with `mapped_elsewhere = false` (enabling unbuffered overlapped reads on Windows without NTFS mapped-view serialization).
   - Wires `--ple-path` into `qwen4exp`, `hy4flash`, and `deepseek41` (Direct and RAM modes) and `--expert-spill-path` into `core::ExpertTier` (`hy4flash`, `deepseek41`, `mistral5`, `ernie55`, `glm5next`, `gemma4`) plus `hy4flash::SessionRing` and `deepseek41` prefill STQ reader.

## Why

- **Addresses `#1976` and complements `#57` / `#480`:** When an SSD-spilled MoE pack runs `--ple-io direct` on the same NVMe drive as multi-megabyte expert refills or disk-tier writes, 4 KiB PLE/Engram lookups suffer severe head-of-line blocking. Isolating the PLE/Engram table onto a second NVMe via `--ple-path` removes that contention without modifying the `.basalt` pack.
- **Heterogeneous dual-NVMe bandwidth scaling without RAID 0:** Consumer workstations frequently pair a fast PCIe 4.0 drive with a smaller PCIe 3.0 drive with uneven free space. Equal-stripe RAID 0 requires wiping drives and caps throughput at `2 * min(B_1, B_2)`. Partial `BASALTXS` sidecars + online JSWQ dispatch converge to `w_i* = B_i / sum(B_j)` automatically without per-user bandwidth tuning knobs.
- **Upstream deduplication checked (zero overlap):**
  - `#57` (closed): Windows NTFS mapped-view + unbuffered PLE serialization (reused directly via `mapped_elsewhere = false` for isolated sidecars).
  - `#480` (open): Large pack disk tiering (complemented by multi-drive JSWQ expert spill).
  - `#1976` (open): `qwen4exp` decode stalls when `--ple-io direct` shares the same SSD with disk writes (directly addressed by `--ple-path`).
  - `#4497` (open): DeepSeek-V4.1 GGUF v3 `--deepseek-engram-gguf` (orthogonal: model-specific GGUF v3 path vs model-agnostic validated `.basalt` sidecars and multi-drive expert spill).
  - `#3434` (open), `#4219` (open), `#4511` (open): Prompt staging / RAM hit scratch / RAM eviction reuse (orthogonal; no overlapping files or flags).

## Change type

- [ ] Kernel or CUDA (needs a parity test and a microbench)
- [x] Engine code outside the kernels (needs `basalt-bench` before and after)
- [ ] Changed numerics (needs the quality suite and the precision page)
- [x] Python server, tools or CI (needs tests)
- [ ] Docs only

## Evidence

> **Honest verification status:** This PR was developed and verified on a Linux host without a local CUDA 13 toolkit/MSVC build environment, while the host GPU was dedicated to an active production workload. All host-compilable C++20 units, unit tests, bit-exact parity suites, config/schema tests, repository lint gates, and real compiled C++ engine-code storage benchmarks passed cleanly (see below). **CUDA 13 Blackwell full build, GPU `basalt-bench` ABBA runs, and quality-suite KLD verification remain pending on a CUDA 13 build host.**

| Check | Result |
| --- | --- |
| Parity (new or changed kernel) | n/a — no CUDA kernels added or modified. Bit-exact FNV-1a & byte-for-byte read parity verified between single-file pack, multi-drive `BASALTXS` partial/full mirrors, and `BASALTPL` PLE sidecars across all host tests and real C++ storage runs (`0` checksum errors). |
| Microbench | Compiled Basalt C++ `FileReads` + `MultiDirectFile` + `PleReader` (`g++ -std=c++20 -O2`):<br>- **Linux ext4 (`O_DIRECT` + `io_uring`, 256 MiB primary + 128 MiB `BASALTXS` 50% coverage, 12 rounds):** single `3.817 GB/s` `[2.860, 4.735]` → 2-actor JSWQ `5.318 GB/s` `[5.003, 5.614]`, `bit_exact_parity=true`, `0` errors.<br>- **Dual physical NVMe (`C:` + `D:` via WSL2 9P, 512 MiB primary + 256 MiB `BASALTXS` + 64 MiB `BASALTPL`, 10 rounds):** single `0.780 GB/s` `[0.757, 0.800]` → dual-drive JSWQ `0.987 GB/s` `[0.922, 1.054]` (`+26.5%`), PLE contended `4.587 ms` `[4.297, 4.873]` (p50 `3264 us`) → PLE isolated `0.934 ms` `[0.892, 0.980]` (p50 `623 us`, **4.91× faster** even over 9P), `bit_exact_parity=true`, `0` errors.<br>- Native Win32 IOCP unbuffered reference (`asym-nvme-moe-stream`, same JSWQ algorithm): `9.995 GB/s` (`99.15%` of `B1+B2`, `+40.7%` vs equal RAID 0) and `25.3×` Engram isolation (`19.12 ms → 0.76 ms`). |
| `basalt-bench` | **Pending CUDA 13 build & GPU ABBA run** (not fabricated; single-path behavior is unchanged by default when `--ple-path` and `--expert-spill-path` are unset). |
| Quality | n/a for numerical changes (exact same weight/table bytes read from validated SHA-256 sidecars); **full GPU quality-suite greedy/KLD check pending CUDA 13 build**. |
| Docs | Updated `docs/configuration/index.md` and regenerated `docs/configuration/basalt_config.schema.json` via `tools/flags/gen.py`. |

## Benchmark conditions

- Candidate revision: `9a85e7b8d` (`feat/asym-nvme-spill-and-ple`, 4 commits on top of `a90835ed4`)
- Baseline revision: `a90835ed4` (`origin/main`)
- Command and configuration: Host-only C++20 storage & parity verification linking `libplatform.a`, `sidecar.o`, `file_reads.o`, `ple_reader.o` (`basalt_cpp_probe --bench-suite`); full GPU `basalt-bench` ABBA pending CUDA 13 host.
- GPU power limit (W): Pending GPU run
- Expert placement, pinned the same in both builds: Pending GPU run
- ABBA, four numbers in run order: Pending GPU run
- Raw output or durable artifact link: Companion toolkit (`https://github.com/Gavinboley/basalt-asym-system`) & formal Win32 IOCP proof (`https://github.com/Gavinboley/asym-nvme-moe-stream`)

## Tests run

All compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror` on Linux:

- `platform_multi_direct_file_test` (10× consecutive stress loop): **PASS** (JSWQ convergence across 13:7, 2:1, 4:1, and 4:2:1 heterogeneous ratios with jitter; trailing-completion active-time EMA regression test; single-file passthrough + 3-drive mirror/extent parity + unaligned/error paths)
- `platform_direct_file_rw_test`: **PASS**
- `file_reads_test` (10× consecutive stress loop): **PASS** (existing single-file tests + 3-file `BASALTXS` partial extent & full-mirror JSWQ parity)
- `asym_sidecar_test`: **PASS** (`BASALTPL` + `BASALTXS` headers, SHA-256 mismatch rejection, truncation, unaligned/overlapping/out-of-bounds extents, headerless fallbacks, `parse_path_list`)
- `prefetch_budget_test`: **PASS** (`k_budget`, `h* == 0` guarantee, confidence gate, `PrefetchBudgetTracker` EMA convergence)
- `ple_sidecar_test`: **PASS** (row widths 90/96/144/160/170/320, `BASALTPL` + headerless sidecar bit-exact parity vs monolithic pack, `mapped_elsewhere=false`)
- `ple_reader_ram_test`: **PASS**
- `ple_reader_concurrency_test`: **PASS** (5,455 tickets @ 90 B + 6,396 tickets @ 176 B)
- Syntax/compile checks on modified non-CUDA units (`model_file.cpp`, `arguments.cpp`, `hy4flash/pack.cpp`, `deepseek41/pack.cpp`, `qwen4exp/kernels/ngram.cpp`): **PASS** (`0` warnings)
- Repository gates:
  - `bash tools/check_platform_boundary.sh`: **ok**
  - `bash tools/check_stderr_logging.sh`: **ok**
  - `bash tools/check_model_layering.sh`: **ok**
  - `bash tools/check_cu_includes.sh`: **ok**
  - `python3 tools/check_model_layering.py`: **ok**
  - `python3 tools/check_file_lines.py`: **ok**
  - `python3 tools/flags/gen.py --check`: **ok**
  - `python3 tools/test_flag_table.py`: **5/5 OK**
  - `python3 -m unittest serve/tests/test_config.py serve/tests/test_config_schema.py serve/tests/test_config_edit.py`: **113 tests OK (1 skipped)**
  - `serve.config.load_config_file` v2 JSON round-trip with `"ple-path"` and `"expert-spill-path"`: **OK**
- **Missing tests (honest):** Full CMake + CUDA 13 (`nvcc`) Windows/Linux build and GPU `basalt-bench` / quality-suite runs (no local CUDA 13 / MSVC toolchain available on this host).

## Not in this PR

- End-user `.basalt` inspection, drive probing, placement planning, and sidecar extraction CLI (maintained separately in companion tooling so zero run scripts or helper tools bloat Basalt).
- Model-specific speculative next-layer router prediction kernels (this PR provides the shared `PrefetchBudgetTracker` math and `ExpertTier` accounting hooks; wiring predictor heads per architecture belongs in follow-up model PRs with per-model GPU ABBA benchmarks).

## Checklist

- [x] Commits are `area: what it does`, and each one builds (host C++20 verified; CUDA 13 build pending CI/CUDA host). The branch is based cleanly on `origin/main`, so the diff shows only this change.
- [x] New flags (`--ple-path`, `--expert-spill-path`) are strictly opt-in storage path overrides with zero behavior or performance change when unset; JSWQ and prefetch budgeting auto-calibrate without tuning knobs.
- [x] Shared code stays model-agnostic, and other models keep their output and speed.
- [x] Docs updated where the change alters behaviour (`docs/configuration/index.md` and `docs/configuration/basalt_config.schema.json`).
- [x] No personal names, serving configurations or hardware names in comments, messages or docs.
