# Architecture

`basalt-asym-system` cleanly separates **end-user disk orchestration** (discovery, probing, planning, extraction, and verification) from **`jesdga95/basalt`'s zero-bloat C++ engine layer**, preserving Basalt's strict design rules (one fast path, no env-var knobs, no run scripts inside the engine repo, auto-calibrated runtime behavior).

## 3-Layer Stack

```mermaid
flowchart LR
    subgraph L1["Layer 1: Formal Proof & Win32 IOCP Microbench"]
        A["asym-nvme-moe-stream<br/>Minimax JSWQ proof, 296 GB verified<br/>9.995 GB/s (99.15% B1+B2), 25.3x Engram"]
    end

    subgraph L2["Layer 2: End-User Companion System (basalt-asym-system)"]
        B1["asym_planner.py inspect<br/>Read-only .basalt v2/v3 parser"]
        B2["nvme_probe.py / basalt_cpp_probe<br/>Real drive BW & 4 KiB latency (95% CI)"]
        B3["asym_planner.py plan<br/>HDD guard, free-space reserve,<br/>CLI & basalt_config.json v2"]
        B4["asym_planner.py extract-sidecars & verify<br/>Atomic BASALTPL / BASALTXS + SHA-256"]
        B1 --> B3
        B2 --> B3
        B3 --> B4
    end

    subgraph L3["Layer 3: Upstream Basalt PR (feat/asym-nvme-spill-and-ple)"]
        C1["platform::MultiDirectFile + JswqScheduler<br/>Per-drive worker actor (io_uring & Win32 IOCP)<br/>Batched submit_batch() & zero-overhead passthrough"]
        C2["core::sidecar + core::FileReads<br/>BASALTPL / BASALTXS + open-time spot check<br/>--expert-spill-path JSWQ (ExpertTier + Prompt rings)"]
        C3["ngram::PleReader + tools/sidecar.py<br/>--ple-path isolated direct I/O (mapped_elsewhere=false)<br/>64 MiB default extents, interleaved multi-drive phases"]
        C1 --> C2
        C2 --> C3
    end

    A --> B2
    A --> C1
    B4 -->|"BASALTPL (.basaltpl)<br/>BASALTXS (.basaltxs)"| C2
    B3 -->|"--ple-path & --expert-spill-path<br/>or basalt_config.json v2"| C3
```

---

## Sidecar Wire Formats (Little-Endian, 4096-Byte Aligned)

Both formats are defined in `include/basalt/core/sidecar.hpp` and written/verified byte-for-byte by `asym_planner.py`:

### 1. `BASALTPL` — Isolated PLE / Engram Table Sidecar

| Offset | Size | Field | Validation Rule |
|---:|---:|---|---|
| `0` | 8 B | `magic` | `"BASALTPL"` |
| `8` | 4 B | `version` | `1` |
| `12` | 4 B | `reserved` | `0` |
| `16` | 8 B | `row_bytes` | Exact match against pack's PLE/Engram row width |
| `24` | 8 B | `n_rows` | Exact match against pack's row count |
| `32` | 8 B | `data_offset` | Multiple of `4096`, `>= 4096` (header page zero-padded) |
| `40` | 8 B | `data_bytes` | Exact `n_rows * row_bytes`, `<= file_size - data_offset` |
| `48` | 32 B | `sha256` | Verified against pack's `engram` section digest when present |
| `data_offset` | padded | payload | Raw table rows, zero-padded to a 4096-byte boundary for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` |

*(Basalt also accepts a headerless raw file whose exact byte length equals `n_rows * row_bytes`.)*

### 2. `BASALTXS` — Partial or Full Expert-Spill Sidecar

| Offset | Size | Field | Validation Rule |
|---:|---:|---|---|
| `0` | 8 B | `magic` | `"BASALTXS"` |
| `8` | 4 B | `version` | `1` |
| `12` | 4 B | `n_extents` | `1..65536` |
| `16` | 8 B | `source_bytes` | Exact match against primary pack's `experts` section size |
| `24` | 8 B | `data_offset` | Multiple of `4096`, `>= 64 + 24 * n_extents` |
| `32` | 32 B | `section_sha256` | Exact match against primary pack's `experts` section SHA-256 |
| `64` | `24 * n_extents` | `extents[]` | Sorted, disjoint `{section_offset, length, local_offset}`, all 4096-aligned |
| `data_offset` | ... | payload | Contiguous extent payloads addressed by `local_offset` |

*(Basalt also accepts a headerless full-pack mirror or raw `experts`-section mirror.)*

---

## Threading & Platform I/O Safety

- **Single-Drive Fast Path:** When `--expert-spill-path` is unset, `MultiDirectFile` forwards `submit`, `submit_batch`, `wait`, and `wake` straight to the single `DirectFile` with zero extra threads, zero locks, and zero behavior change.
- **Per-Drive Actor Model (Multi-Drive):** When secondary spill sidecars are attached, `MultiDirectFile` spawns one owner worker thread per backing `DirectFile`. Only that drive's worker calls `submit_batch()` and `wait()` (preserving Linux `io_uring`'s single-owner ring invariant and Windows IOCP overlapped safety), while `MultiDirectFile::submit_batch()` groups a wave's `ReadRequest`s per drive under a single scheduling lock and pushes each drive's entire sub-batch with at most one coalesced `DirectFile::wake()` (`eventfd` on Linux, `PostQueuedCompletionStatus` on Windows).
- **Active-Time JSWQ EMA:** Each drive accumulates active busy microseconds across bursts and emits an EMA throughput update once `window_active_us >= 2000 us`, avoiding both idle-gap deflation and short-tail burst spikes.
- **Isolated PLE Direct I/O (`mapped_elsewhere = false`):** When `--ple-path` points to a separate file not memory-mapped by the model loader, `PleReader` opens it with `mapped_elsewhere = false` so Windows NTFS uses unbuffered overlapped `FILE_FLAG_NO_BUFFERING` without page-cache contention or NTFS single-stream serialization.

---

## Building the Native C++ Probe Against Basalt

From a checkout of the Basalt PR branch (`feat/asym-nvme-spill-and-ple`):

```bash
# Linux (after building Basalt platform/core/ngram objects with g++ or CMake)
g++ -std=c++20 -O2 -I/path/to/basalt/include \
  bench/basalt_cpp_probe.cpp \
  /path/to/build/file_reads.o /path/to/build/sidecar.o /path/to/build/ple_reader.o \
  /path/to/build/libplatform.a -lpthread -o build/basalt_cpp_probe

# Probe candidate drives via real Basalt C++ code:
python3 asym_planner.py probe /mnt/nvme0 /mnt/nvme1 --cpp-bin build/basalt_cpp_probe --out probe.json
```
