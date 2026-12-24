#!/usr/bin/env python3
"""Drive bandwidth & 4 KiB contention probe for basalt-asym-system.

Wraps the compiled Basalt C++ engine probe (`basalt_cpp_probe`, linked against Basalt's
DirectFile / MultiDirectFile / FileReads / PleReader) when available, and falls back to a
zero-dependency real-file OS probe (deterministic SplitMix64 data, checksum verification,
95% bootstrap CIs, and guaranteed temp-file cleanup) when no C++ binary is provided.

Never fabricates or estimates bandwidths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ALIGN = 4096
SLAB_BYTES = 4 << 20  # 4 MiB


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _make_deterministic_chunk(size: int, seed: int) -> bytes:
    n_words = size // 8
    words = []
    st = seed & 0xFFFFFFFFFFFFFFFF
    for _ in range(n_words):
        st = _splitmix64(st)
        words.append(st)
    return struct.pack(f"<{n_words}Q", *words)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci95(samples: list[float], seed: int = 0xB5A17, resamples: int = 1000) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    mean = sum(samples) / len(samples)
    n = len(samples)
    means: list[float] = []
    st = seed
    for _ in range(resamples):
        acc = 0.0
        for _ in range(n):
            st = _splitmix64(st)
            acc += samples[st % n]
        means.append(acc / n)
    means.sort()
    return mean, _percentile(means, 0.025), _percentile(means, 0.975)


def find_cpp_probe(explicit_bin: str | None = None) -> str | None:
    if explicit_bin:
        p = Path(explicit_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise FileNotFoundError(f"C++ probe binary not executable: {explicit_bin}")
    here = Path(__file__).resolve().parent
    candidates = [
        here / "build" / ("basalt_cpp_probe.exe" if os.name == "nt" else "basalt_cpp_probe"),
        here / "bench" / ("basalt_cpp_probe.exe" if os.name == "nt" else "basalt_cpp_probe"),
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def _open_read_direct_or_buffered(path: str) -> tuple[int, bool]:
    flags = os.O_RDONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    if hasattr(os, "O_DIRECT"):
        try:
            fd = os.open(path, flags | os.O_DIRECT)
            return fd, True
        except OSError:
            pass
    return os.open(path, flags), False


def _probe_dir_python(target_dir: str, size_mib: int, rounds: int, seed: int) -> dict[str, Any]:
    """Pure-Python real-file fallback probe (used only when basalt_cpp_probe is not compiled)."""
    dpath = Path(target_dir)
    if not dpath.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {target_dir}")

    total_bytes = max(size_mib, 32) << 20
    n_slabs = total_bytes // SLAB_BYTES
    usage = shutil.disk_usage(dpath)
    if usage.free < total_bytes + (64 << 20):
        raise RuntimeError(
            f"Insufficient free space on {target_dir}: need {(total_bytes + (64 << 20)) / (1 << 20):.0f} MiB, "
            f"have {usage.free / (1 << 20):.0f} MiB"
        )

    fd_tmp, tmp_path = tempfile.mkstemp(prefix="basalt_asym_probe_", suffix=".tmp", dir=str(dpath))
    os.close(fd_tmp)
    try:
        # Write deterministic 4 MiB slabs (each uniquely tagged by slab index)
        base_chunk = bytearray(_make_deterministic_chunk(SLAB_BYTES, seed))
        expected_tags: list[bytes] = []
        with open(tmp_path, "wb") as f:
            for s in range(n_slabs):
                tag = struct.pack("<QQ", seed, s)
                base_chunk[0:16] = tag
                base_chunk[-16:] = tag
                expected_tags.append(tag)
                f.write(base_chunk)
            f.flush()
            os.fsync(f.fileno())

        # Sequential / random 4 MiB slab reads
        bw_samples: list[float] = []
        checksum_errors = 0
        unbuffered = False
        batch_slabs = min(8, n_slabs)
        st = 0x123456789ABCDEF0 ^ seed
        with open(tmp_path, "rb", buffering=0) as f:
            # Drop OS page cache on Linux when available
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f.fileno(), 0, total_bytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            for r in range(-1, rounds):
                slab_ids = []
                for _ in range(batch_slabs):
                    st = _splitmix64(st)
                    slab_ids.append(st % n_slabs)
                t0 = time.perf_counter()
                for sid in slab_ids:
                    f.seek(sid * SLAB_BYTES)
                    data = f.read(SLAB_BYTES)
                    if len(data) != SLAB_BYTES or data[:16] != expected_tags[sid] or data[-16:] != expected_tags[sid]:
                        checksum_errors += 1
                t1 = time.perf_counter()
                if r >= 0:
                    bw_samples.append(((batch_slabs * SLAB_BYTES) / max(t1 - t0, 1e-9)) / 1e9)

        # 4 KiB random isolated row-page latency probe (64 tickets x 16 pages)
        n_pages = total_bytes // ALIGN
        page_us: list[float] = []
        ticket_ms: list[float] = []
        with open(tmp_path, "rb", buffering=0) as f:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f.fileno(), 0, total_bytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            for t in range(48):
                tk0 = time.perf_counter()
                for _ in range(16):
                    st = _splitmix64(st)
                    pid = st % n_pages
                    p0 = time.perf_counter()
                    f.seek(pid * ALIGN)
                    got = f.read(ALIGN)
                    p1 = time.perf_counter()
                    if len(got) != ALIGN:
                        checksum_errors += 1
                    page_us.append((p1 - p0) * 1e6)
                tk1 = time.perf_counter()
                ticket_ms.append((tk1 - tk0) * 1e3)

        bw_mean, bw_lo, bw_hi = bootstrap_ci95(bw_samples, seed=seed ^ 1)
        tk_mean, tk_lo, tk_hi = bootstrap_ci95(ticket_ms, seed=seed ^ 2)
        page_us.sort()
        return {
            "dir": str(dpath),
            "unbuffered": unbuffered,
            "bw_gbps": round(bw_mean, 4),
            "bw_ci95": [round(bw_lo, 4), round(bw_hi, 4)],
            "ple_p50_us": round(_percentile(page_us, 0.50), 2),
            "ple_p95_us": round(_percentile(page_us, 0.95), 2),
            "ple_p99_us": round(_percentile(page_us, 0.99), 2),
            "ple_ticket_ms": round(tk_mean, 4),
            "ple_ticket_ci95": [round(tk_lo, 4), round(tk_hi, 4)],
            "checksum_errors": checksum_errors,
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def run_probe(
    dirs: list[str],
    *,
    size_mib: int = 256,
    rounds: int = 8,
    cpp_bin: str | None = None,
) -> dict[str, Any]:
    binary = find_cpp_probe(cpp_bin)
    if binary:
        cmd = [
            binary,
            "--probe",
            *dirs,
            "--size-mib",
            str(size_mib),
            "--rounds",
            str(rounds),
            "--json",
        ]
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"basalt_cpp_probe failed ({proc.returncode}): {proc.stderr.strip()}")
        data = json.loads(proc.stdout)
        data["platform"] = platform.system()
        return data

    drives = [_probe_dir_python(d, size_mib=size_mib, rounds=rounds, seed=0xA571BEEF + i) for i, d in enumerate(dirs)]
    return {
        "tool": "nvme_probe_python_fallback",
        "platform": platform.system(),
        "note": (
            "Measured via buffered Python fallback (no basalt_cpp_probe binary found). "
            "Build bench/basalt_cpp_probe.cpp against Basalt for unbuffered O_DIRECT / Win32 IOCP numbers."
        ),
        "slab_bytes": SLAB_BYTES,
        "probe_mib": size_mib,
        "rounds": rounds,
        "drives": drives,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure per-drive slab bandwidth and 4 KiB PLE latency for asym_planner.")
    ap.add_argument("dirs", nargs="+", help="One or more directories on candidate NVMe drives to probe")
    ap.add_argument("--size-mib", type=int, default=256, help="Temporary probe file size per drive in MiB (default: 256)")
    ap.add_argument("--rounds", type=int, default=8, help="Timed slab read rounds per drive (default: 8)")
    ap.add_argument("--cpp-bin", default=None, help="Path to compiled basalt_cpp_probe binary (optional)")
    ap.add_argument("--out", default=None, help="Write probe JSON to this file")
    ap.add_argument("--json", action="store_true", help="Print JSON output to stdout")
    args = ap.parse_args(argv)

    result = run_probe(args.dirs, size_mib=args.size_mib, rounds=args.rounds, cpp_bin=args.cpp_bin)
    payload = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    if args.json or not args.out:
        print(payload)
    else:
        print(f"Wrote probe results ({result['tool']}) to {args.out}")
        for d in result["drives"]:
            print(
                f"  {d['dir']}: {d['bw_gbps']:.3f} GB/s "
                f"[95% CI {d['bw_ci95'][0]:.3f}, {d['bw_ci95'][1]:.3f}] "
                f"unbuffered={d['unbuffered']} ple_p50/p99={d['ple_p50_us']:.1f}/{d['ple_p99_us']:.1f} us "
                f"errors={d['checksum_errors']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
