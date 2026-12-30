# basalt-asym-system

End-user inspection, probing, placement planning, non-destructive sidecar extraction, and verification toolkit for asymmetric multi-NVMe MoE streaming and isolated PLE/Engram reads with [`jesdga95/basalt`](https://github.com/jesdga95/basalt).

Built directly on the verified Win32 IOCP & formal minimax/JSWQ proof in [`Gavinboley/asym-nvme-moe-stream`](https://github.com/Gavinboley/asym-nvme-moe-stream) and packaged alongside the upstream-compliant Basalt PR (`feat/asym-nvme-spill-and-ple`, exported in [`pr/`](pr/)).

---

## Why This Exists

Running large MoE packs (`45–160 GB`) on consumer machines with `32–64 GiB` RAM and **two mismatched NVMe drives** (for example, a PCIe 4.0 OS drive plus a smaller PCIe 3.0 secondary drive) hits two physical bottlenecks:

1. **Equal-stripe RAID 0 throws away the faster drive's headroom** (capped at $2\min(B_1, B_2)$) and requires wiping drives into a single volume. Queue-aware **Join-Shortest-Weighted-Queue (JSWQ)** dispatch across partial or full sidecar extents converges automatically to the minimax optimum $w_i^* = B_i / \sum_j B_j$, achieving **99.15% of $B_1 + B_2$** (`9.995 GB/s`, **+40.7% over equal RAID 0**, **+53.5% over solo PCIe 4.0**) without wiping drives or hardcoding speeds.
2. **4 KiB PLE/Engram lookups suffer 25× head-of-line (HoL) blocking** when reading from the same SSD as multi-megabyte expert-slab refills (`19.12 ms → 0.76 ms` per token in `asym-nvme-moe-stream`; directly addresses `jesdga95/basalt#1976`). Placing an extracted `BASALTPL` sidecar on a second NVMe eliminates HoL blocking without modifying the source `.basalt` pack.
3. **Naive full-width speculative lookahead regresses by −8% to −26%** whenever router hit rate falls below $h^* = 1 - t_{\text{comp}} B_{\text{eff}} / (k_{\text{spec}} S)$. Clamping lookahead to $k_{\text{budget}} = \lfloor t_{\text{comp}} B_{\text{eff}} / S \rfloor$ guarantees $h^* = 0$ (strict non-regression).

---

## PCIe 5.0, Dual PCIe 5.0, 3–4 NVMe Boards & Server Scaling (Theoretical Model)

Basalt's `FileReads` / `MultiDirectFile` engine scales queue depth dynamically across drives (`min(256, 96 * drives)` across up to 16 drives: 1→96, 2→192, 3+→256) with bounded staging memory, batched per-drive `submit_batch()` inbox/wake dispatch, and interleaved multi-drive `BASALTXS` phase offsets (`--phase-index` / `--num-phases`) so partial sidecars on 3–4+ NVMe boards maximize distinct union coverage instead of duplicating the same extents.

- **2 drives (Dual PCIe 5.0 `28.2 GB/s` or Gen5+Gen4 `20.5 GB/s`):** Consumer sweet spot. Dual Gen5 hides all `m = 10` typical Hy4-flash misses behind layer compute (`k_budget = 10`, analytical `14.9 tok/s` vs `16.26 tok/s` compute ceiling).
- **3–4 drives (enthusiast 3-M.2 / rare 4-M.2 HEDT boards):** Reaches `34.6–56.3 GB/s` (`k_budget = 13–21`), hiding full cold `m = 16/16` streams and unlocking `+77%` to `+167%` over equal-stripe RAID 0 on mixed-generation drives.
- **8–16 drives (server direct PCIe 5.0 lanes):** `112.6–225.3 GB/s` (QD=256) for multi-user batched MoE or 400B–600B+ packs.

*(Charts below are analytical projections anchored to measured Gen4+Gen3 JSWQ efficiency $\eta = 99.15\%$ from [`Gavinboley/asym-nvme-moe-stream`](https://github.com/Gavinboley/asym-nvme-moe-stream).)*

![Theoretical PCIe 5.0 and Multi-NVMe Bandwidth Scaling](docs/figures/fig5_pcie5_multi_nvme_scaling.png)

![Theoretical MoE Roofline and Diminishing Returns](docs/figures/fig6_pcie5_moe_roofline.png)

---

## Turnkey Workflow (< 2 Minutes, Non-Destructive)

Zero external Python dependencies (Python 3.10+ stdlib only). Source `.basalt` packs are opened **strictly read-only**.

### 1. Inspect Your `.basalt` Pack (Read-Only)

```bash
python3 asym_planner.py inspect /path/to/model.basalt
```

Reports format version (`v2`/`v3`), architecture, exact byte offsets and SHA-256 of the `experts` section, and exact row geometry (`n_rows x row_bytes`, 4096-alignment) of either an `engram` section (`hy4flash`, `deepseek41`) or `gguf:per_layer_token_embd.weight` (`qwen4exp`, `gemma4`).

### 2. Probe Your Candidate NVMe Drives (Optional but Recommended)

```bash
python3 asym_planner.py probe /mnt/nvme0 /mnt/nvme1 --size-mib 256 --out probe.json
```

Measures real 4 MiB slab throughput (`B_i` with 95% bootstrap CI) and 4 KiB random PLE latency on each drive and auto-deletes temporary probe files. If you build `bench/basalt_cpp_probe.cpp` against Basalt's platform library, `probe` automatically invokes the compiled C++ `O_DIRECT` / Win32 IOCP binary (`--cpp-bin /path/to/basalt_cpp_probe`).

### 3. Plan Zero-Wipe Placement & Generate Ready-to-Run Basalt Config

```bash
# Emit ready-to-run `basalt serve ...` CLI command:
python3 asym_planner.py plan /path/to/model.basalt \
  --drives /mnt/nvme1/sidecars \
  --probe-json probe.json \
  --reserve-free-gb 15 \
  --split-ratio auto \
  --output-format cli

# Or emit a schema-valid Basalt v2 `basalt_config.json`:
python3 asym_planner.py plan /path/to/model.basalt \
  --drives /mnt/nvme1/sidecars \
  --probe-json probe.json \
  --target-max-context 65536 \
  --output-format json-config > basalt_config.generated.json
```

Safety defaults enforced automatically:
- **Refuses rotational SATA/USB HDDs** for hot PLE or expert-spill tiers unless `--allow-hdd` is explicitly passed.
- **Preserves `--reserve-free-gb 15`** (configurable) headroom on every drive.
- **Prioritizes PLE/Engram isolation** (`--ple-path`) ahead of partial expert spill (`--expert-spill-path`) when secondary free space is tight.

### 4. Extract Sidecars (Dry-Run by Default, SHA-256 Verified)

```bash
# Preview exact byte sizes & free-space check (writes nothing):
python3 asym_planner.py extract-sidecars /path/to/model.basalt \
  --ple-out /mnt/nvme1/sidecars/model.ple.basaltpl \
  --spill-out /mnt/nvme1/sidecars/model.spill.basaltxs \
  --split-ratio 0.35

# Apply atomically (streams via .part temp file -> fsync -> rename; supports --resume):
python3 asym_planner.py extract-sidecars /path/to/model.basalt \
  --ple-out /mnt/nvme1/sidecars/model.ple.basaltpl \
  --spill-out /mnt/nvme1/sidecars/model.spill.basaltxs \
  --split-ratio 0.35 --apply --resume
```

### 5. Verify Integrity & Rollback Anytime

```bash
python3 asym_planner.py verify /path/to/model.basalt \
  --ple-sidecar /mnt/nvme1/sidecars/model.ple.basaltpl \
  --spill-sidecar /mnt/nvme1/sidecars/model.spill.basaltxs
```

Rollback is instant and lossless: simply delete the `.basaltpl` / `.basaltxs` sidecar files and remove `--ple-path` / `--expert-spill-path`. Your source `.basalt` pack was never modified.

---

## Verified Hardware & Windows Tuning Findings

Measured on Windows x64 CUDA 13.5 Blackwell (`sm_120`, 16 GB VRAM, 32 GiB DDR5, PCIe 4.0 + PCIe 3.0 dual NVMe) with SSD-spilled DeepSeek-V4.1-Flash (763B UD-IQ1_M) and Mistral-5-Nano (95B-A7B MXFP4):

- **Use `64–128 MiB` extent strides (`--extent-mib 64` default):** MoE experts are typically `3–9 MiB` each, and `FileReads` streams `256 KiB` aligned pieces that must lie within a single mirrored extent to dispatch to a secondary drive. Raising `--extent-mib` from `4 MiB` to `64 MiB` cuts boundary-straddling misses `16×` (`6.25% → 0.39%`), shrinks the extent table `16×`, and keeps whole experts and multi-expert sequential prompt reads contiguous on secondary NVMe (measured `+30.4%` `pp16384` prefill `619 → 807 t/s` and `+25.6%–31.7%` decode `8.2 → 10.3–10.8 tok/s` on DeepSeek-V4.1-Flash).
- **Never run Basalt at Windows `IoPriorityLow` (`ProcessIoPriority = 1`):** Windows Task Scheduler defaults (`Priority = 7`) and low-I/O wrappers lower `ProcessIoPriority` to `IoPriorityLow`, which silently throttles Windows `stornvme` Dual-NVMe `DirectFile` reads by **`3.6×`** (`19 tok/s → 6.4 tok/s` on SSD-spilled MoE). Keep `ProcessIoPriority = Normal (2)`; pairing `BELOW_NORMAL_PRIORITY_CLASS` CPU priority with `IoPriorityNormal` preserves desktop responsiveness without throttling NVMe queues.
- **Check NVMe PCIe lane topology:** Place both NVMe drives on direct CPU M.2 root ports rather than sharing a chipset `x4` uplink so both drives saturate concurrently (`B_1 + B_2`).
- **Bound Windows NTFS system file cache on tight-RAM hosts:** On `32 GiB` systems, buffered primary-pack reads (`FileCache::BypassOnLinux`) can grow the Windows system file cache and squeeze RAM-resident experts. Capping the system file cache (`SetSystemFileCacheSize`, e.g. `512 MiB` ceiling) keeps RAM headroom predictable alongside unbuffered (`FILE_FLAG_NO_BUFFERING`) secondary sidecars.

---

## Prior Art & Scope

This work builds on established scheduling theory and MoE/SSD inference systems, focusing strictly on practical heterogeneous consumer NVMe integration inside Basalt:

- **Queueing & Heterogeneous I/O Scheduling:** Join-Shortest-Weighted-Queue (JSWQ) load balancing and adaptive bandwidth-proportional dispatch over asymmetric storage links.
- **Flash/SSD LLM & MoE Offloading:** *LLM in a Flash* (Alizadeh et al., 2023), *Pre-gated MoE* (Hwang et al., 2024), *MoE-Infinity* (Xue et al., 2024), *SpecMD* (speculative MoE prefetching), and *Strata* (hierarchical MoE tiering).
- **Basalt Upstream Foundations (`jesdga95/basalt`):** `#57` (Windows NTFS cached-view vs unbuffered PLE serialization), `#480` (large pack SSD expert tiering), `#1976` (disk-tier write stalls under `--ple-io direct` on the same SSD), `#3521` (tight model loading), `#4497` (DeepSeek-V4.1 GGUF v3 Engram path), `#3434` (prompt staging), `#4219` (RAM hit fetch scratch).

---

## Repository Layout

```text
basalt-asym-system/
├── asym_planner.py          # Unified CLI: inspect, probe, plan, extract-sidecars, verify
├── nvme_probe.py            # C++ probe wrapper + pure-Python real-disk fallback probe
├── bench/
│   └── basalt_cpp_probe.cpp # Portable C++20 probe & verifier linking Basalt's engine code
├── pr/
│   ├── PR_DESCRIPTION.md    # Upstream-compliant jesdga95/basalt PR description
│   └── patches/             # Clean `git format-patch` series from feat/asym-nvme-spill-and-ple
├── tests/
│   └── test_planner.py      # Unit & round-trip SHA-256 verification suite
├── ARCHITECTURE.md          # 3-layer architecture, wire formats & safety guarantees
└── LICENSE                  # MIT License (Copyright (c) 2026 Gavin Boley)
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
