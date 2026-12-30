## What this changes

Adds model-agnostic asymmetric multi-NVMe expert-spill reading, isolated PLE/Engram sidecar support, and a sidecar extraction/verification tool across the shared platform, core, ngram, model-loading, and tooling layers:

1. **Platform (`platform::MultiDirectFile` + `platform::JswqScheduler`):**
   - Adds a multi-drive unbuffered async reader composing existing `platform::DirectFile` (POSIX `O_DIRECT` + `io_uring`/pread pool and Windows `FILE_FLAG_NO_BUFFERING` + IOCP).
   - Zero-overhead single-file passthrough when no secondary paths are configured (default).
   - When secondary files are attached, dispatches each aligned read across covering drives via Join-Shortest-Weighted-Queue (`argmin_i ((in_flight_i + req_bytes) / bw_i)`) with an active-time EMA bandwidth estimator, per-drive worker thread ownership, batched per-drive `submit_batch()` inbox/wake dispatch, and automatic drive demotion/recovery on I/O failures.
2. **Core (`core::sidecar`, `core::FileReads`):**
   - Adds validated little-endian 4096-aligned sidecar formats (`BASALTPL` for PLE/Engram tables, `BASALTXS` for partial or full expert-section extents, plus headerless exact-size fallbacks) with magic, version, alignment, bounds, SHA-256, and live spot-check byte verification against the pack on open (fail fast via `basalt::log::error`, never silently serve mismatched bytes).
   - Extends `core::FileReads::open` to attach validated `--expert-spill-path` sidecars, scale queue depth per drive, and expose `drive_count()`, `effective_bw_bps()`, and `drive_stats()`.
3. **CLI, Config Schema, N-Gram, Models & Tools:**
   - Adds `--ple-path <file>` and `--expert-spill-path <p1,p2,...>` in `data/flags.toml` (regenerated `flag_table.inc`, `flag_help.inc`, `docs/configuration/basalt_config.schema.json`, `docs/configuration/index.md`). Both work identically via CLI and `basalt_config.json` v2.
   - Adds `mapped_elsewhere` parameter (default `true`) to `ngram::PleReader::open` so an isolated `--ple-path` sidecar opens with `mapped_elsewhere = false` (enabling unbuffered overlapped reads on Windows without NTFS mapped-view serialization).
   - Wires `--ple-path` into `qwen4exp`, `hy4flash`, and `deepseek41` (Direct and RAM modes) and `--expert-spill-path` into `core::ExpertTier` (`hy4flash`, `deepseek41`, `mistral5`, `ernie55`, `glm5next`, `gemma4`) plus `hy4flash::SessionRing`, `mistral5::PromptFileRing`, and `deepseek41` prefill readers (`prefill_ffn_stq.cpp` and `prefill_ffn_ahead.cpp`).
   - Adds `tools/sidecar.py` (and `tools/test_sidecar.py`) to inspect packs and extract/verify `BASALTPL` and `BASALTXS` sidecars (defaulting to `--extent-mib 64` so multi-MiB MoE experts avoid extent-boundary straddling).

## Why

- **Addresses `#1976` and complements `#57` / `#480`:** When an SSD-spilled MoE pack runs `--ple-io direct` on the same NVMe drive as multi-megabyte expert refills or disk-tier writes, 4 KiB PLE/Engram lookups suffer severe head-of-line blocking. Isolating the PLE/Engram table onto a second NVMe via `--ple-path` removes that contention without modifying the `.basalt` pack.
- **Heterogeneous dual-NVMe bandwidth scaling without RAID 0:** Consumer workstations frequently pair a fast PCIe 4.0 drive with a smaller PCIe 3.0 drive with uneven free space. Equal-stripe RAID 0 requires wiping drives and caps throughput at `2 * min(B_1, B_2)`. Partial `BASALTXS` sidecars + online JSWQ dispatch converge to `w_i* = B_i / sum(B_j)` automatically without per-user bandwidth tuning knobs.
- **Zero-overhead opt-in design:** When neither flag is passed, `MultiDirectFile` delegates directly to the existing single `DirectFile` path with no extra threads or scheduling overhead.
- **Upstream deduplication checked (zero overlap):**
  - `#57` (closed): Windows NTFS mapped-view + unbuffered PLE serialization (reused directly via `mapped_elsewhere = false` for isolated sidecars).
  - `#480` (open): Large pack disk tiering (complemented by multi-drive JSWQ expert spill).
  - `#1976` (open): `qwen4exp` decode stalls when `--ple-io direct` shares the same SSD with disk writes (directly addressed by `--ple-path`).
  - `#4497` (open): DeepSeek-V4.1 GGUF v3 `--deepseek-engram-gguf` (orthogonal: model-specific GGUF v3 path vs model-agnostic validated `.basalt` sidecars and multi-drive expert spill).

## Change type

- [ ] Kernel or CUDA (needs a parity test and a microbench)
- [x] Engine code outside the kernels (needs `basalt-bench` before and after)
- [ ] Changed numerics (needs the quality suite and the precision page)
- [x] Python server, tools or CI (needs tests)
- [ ] Docs only

## Evidence

Full native Windows x64 CUDA 13.5 Blackwell (`sm_120`, MSVC 14.44) engine build + real GPU `basalt-bench` measurements on SSD-spilled DeepSeek-V4.1-Flash (763B UD-IQ1_M) across heterogeneous dual NVMe drives (primary PCIe 4.0 NVMe + secondary PCIe 3.0 NVMe holding an 80%-coverage 98.5 GiB `BASALTXS` sidecar), plus full Linux `g++ -Werror` and Windows MSVC `/W4 /WX` host test suites:

| Check | Result |
| --- | --- |
| Parity (new or changed kernel) | n/a — no CUDA kernels added or modified. Bit-exact FNV-1a & byte-for-byte read parity verified across all host tests (`0` errors). On GPU `basalt-bench` `pp16384` (15,435 prompt + 32 generated tokens), single-NVMe and dual-NVMe produced bit-identical draft and routing counts (`13 of 19` drafts accepted, `236 hits / 5284 lookups`, `2828 / 8112` PCIe routed). |
| Microbench | Compiled Basalt C++ `FileReads` + `MultiDirectFile` + `PleReader` (`g++ -std=c++20 -O2`):<br>- **Linux ext4 (`O_DIRECT` + `io_uring`, 256 MiB primary + 128 MiB `BASALTXS` 50% coverage, 12 rounds):** single `3.817 GB/s` `[2.860, 4.735]` → 2-actor JSWQ `5.318 GB/s` `[5.003, 5.614]`, `0` errors.<br>- **Native Win32 IOCP unbuffered reference (`asym-nvme-moe-stream`, same JSWQ algorithm):** `9.995 GB/s` (`99.15%` of `B1+B2`, `+40.7%` vs equal RAID 0) and `25.3×` PLE/Engram isolation (`19.12 ms → 0.76 ms`). |
| `basalt-bench` | **Windows x64 CUDA 13.5 (`sm_120`, RTX 5070 Ti 16 GB, `power limit 400 W` recorded by `basalt-bench`), SSD-spilled DeepSeek-V4.1-Flash UD-IQ1_M (single NVMe vs `--expert-spill-path` 80% `BASALTXS` sidecar, `2 backing files active via JSWQ (depth 192)`):**<br>- **`pp16384` (15,435 tokens, identical placement: `RAM 15 / file 369`, `14,760` experts on SSD = `118.3 GiB`, `VRAM 12 copies`, `5267 MiB` free):** single NVMe **`619 t/s`** engine (`610 t/s` wall) → dual NVMe **`807 t/s`** engine (`796 t/s` wall, **`+30.4%`**); 32-token decode tail **`6.0 → 7.3 tok/s (+21.7%)`**; FFN chunks `7861/14872 ms → 6131/10768 ms`.<br>- **`tg conv` (`--seed 1`):** single NVMe **`8.2 tok/s`** (`budget=6`, `14,800` experts on SSD, `88.7%` accept) → dual NVMe **`10.8 tok/s`** (`budget=6`, `14,640` on SSD, `89.9%` accept, **`+31.7%`**) and **`10.3 tok/s`** (`budget=4`, `14,880` on SSD, `88.6%` accept, **`+25.6%`**).<br>- *Note:* Measurements above are matched single-session A/B pairs on the candidate CUDA 13.5 build (functionally identical to HEAD except the `clock.hpp` include fix); when flags are unset, `MultiDirectFile` is a direct passthrough to `DirectFile`. A formal 4-run ABBA run against unmodified `main` can be added if requested. |
| Quality | n/a for numerical changes — exact same weight/table bytes read from SHA-256 + open-time spot-check validated sidecars; identical GPU draft acceptance (`13/19`) and expert cache hit counts (`236/5284`) observed between single- and dual-drive `pp16384` runs. |
| Docs | Updated `docs/configuration/index.md` and regenerated `docs/configuration/basalt_config.schema.json` via `tools/flags/gen.py`. |

## Benchmark conditions

- Candidate revision: `1ab3bcc146` (10 clean commits on top of `a6767556a3`); GPU `basalt-bench` measured on the full Windows CUDA 13.5 build (`ce5acf48e4`, prior to follow-up `PleReader::open` `backing_fd`, `mistral5::PromptFileRing` spill wiring, `submit_batch` batching, and `sidecar.py` defaults).
- Baseline revision: `a6767556a3` (`origin/main`); single-NVMe vs dual-NVMe compared on the same candidate build with `--expert-spill-path` omitted vs set.
- Command and configuration:
  - `pp16384`: `basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt -p 16384 --seed 1 -- --resident-budget-gib 5 --ram-reserve-mib 5120 --pool-workers 12 --kv fp8 --vision --spec 8 --max-context 262144` (baseline: omitted `--expert-spill-path`; candidate: `--expert-spill-path <D: 80% BASALTXS sidecar>`).
  - `tg conv`: `basalt-bench --model DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt -t conv --seed 1 -- --resident-budget-gib 6 --ram-reserve-mib 4096 --max-context 32768 --kv fp8 --vision --spec 8` (omitted vs `--expert-spill-path <D: 80% BASALTXS sidecar>`, plus `budget=4 --ram-reserve-mib 5120`).
- GPU power limit (W): `400 W` (as recorded by `basalt-bench` on RTX 5070 Ti 16 GB, CUDA 13.5).
- Expert placement, pinned the same in both builds: `pp16384`: `main card 0, second card 0, RAM 15, file 369; main card copies 12 (5267 MiB free as the tier opened)`, `14,760` experts on SSD (`118.3 GiB`), CPU pool 12 workers — identical between single- and dual-NVMe runs.
- ABBA, four numbers in run order: Single-session matched A/B pairs measured so far (`pp16384`: `619` single → `807` dual; `tg conv`: `8.2` single → `10.8` / `10.3` dual); full 4-run alternating ABBA available on request.
- Raw output or durable artifact link: Formal Win32 IOCP proof & JSWQ analysis (`https://github.com/Gavinboley/asym-nvme-moe-stream`) and companion tooling (`https://github.com/Gavinboley/basalt-asym-system`).

## Tests run

Every commit builds cleanly; all host C++ tests, Windows MSVC `/W4 /WX` checks, full CUDA 13.5 Blackwell engine build, and all `ci.yml` lint and Python gates pass on `1ab3bcc146`:

- **Linux (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`) — verified per commit on ext4:**
  - `platform_multi_direct_file_test`: **PASS** (JSWQ convergence across 13:7, 2:1, 4:1, 4:2:1 heterogeneous ratios with jitter, trailing-completion active-time EMA, demotion/recovery, single-file passthrough, 3-drive mirror/extent parity)
  - `asym_sidecar_test`: **PASS** (`BASALTPL` + `BASALTXS` headers, SHA-256 mismatch rejection, truncation, unaligned/overlapping/out-of-bounds extents, spot-check failure reasons, headerless fallbacks)
  - `file_reads_test`: **PASS** (single-file tests + 3-file `BASALTXS` partial extent & full-mirror JSWQ parity, 96-per-drive queue depth cap)
  - `ple_sidecar_test`: **PASS** (row widths 90/96/144/160/170/320, `BASALTPL` + headerless sidecar bit-exact parity vs monolithic pack, `mapped_elsewhere=false`)
  - `mistral5_prompt_file_ring_test`: **PASS** (`-O2 -Werror` & ThreadSanitizer; single-file + `BASALTXS` partial sidecar + stale-byte rejection)
- **Windows x64 (`MSVC 14.44 /std:c++20 /O2 /W4 /WX` + CUDA 13.5 `sm_120`):**
  - Full `basalt.exe` + `basalt-bench.exe` CUDA 13.5 engine build & `basalt doctor`: **PASS** (`no problems found`)
  - All host C++ tests (`platform_multi_direct_file_test`, `asym_sidecar_test`, `file_reads_test`, `ple_sidecar_test`) and `clock.hpp` MSVC `/W4 /WX` compile: **PASS**
- **Repository `ci.yml` lint & Python gates (all `rc=0`):**
  - `tools/check_platform_boundary.sh`: **ok**
  - `tools/check_stderr_logging.sh`: **ok**
  - `tools/check_cu_includes.sh`: **ok**
  - `tools/check_heavy_headers.py`: **ok**
  - `tools/check_file_lines.py`: **ok**
  - `tools/check_changelog.py`: **ok**
  - `tools/flags/gen.py --check`: **ok**
  - `tools/check_model_layering.sh` & `tools/check_model_layering.py`: **ok**
  - `python3 tools/test_flag_table.py`: **5/5 OK**
  - `python3 tools/test_sidecar.py`: **8/8 OK** (Linux & Windows NTFS, including self/multi-part/symlink `--out` overwrite protection and 64 MiB default extent planning)
  - `python3 -m unittest serve/tests/test_config.py serve/tests/test_config_schema.py serve/tests/test_config_edit.py`: **93 tests OK (1 skipped)**

## Not in this PR

- Speculative next-layer router prediction kernels (any per-architecture prefetch head belongs in follow-up model PRs with per-model GPU ABBA benchmarks).

## Checklist

- [x] Commits are `area: what it does`, and each one builds. The branch is cleanly rebased onto `origin/main` (`a6767556a3`) as 10 logical commits, so the diff shows only this change.
- [x] New flags (`--ple-path`, `--expert-spill-path`) are strictly opt-in storage path overrides with zero behavior or performance change when unset; JSWQ auto-calibrates without tuning knobs.
- [x] Shared code stays model-agnostic, and other models keep their output and speed.
- [x] Docs updated where the change alters behaviour (`docs/configuration/index.md` and `docs/configuration/basalt_config.schema.json`).
- [x] No personal names, serving configurations or hardware names in comments, messages or docs.
