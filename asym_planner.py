#!/usr/bin/env python3
"""asym_planner.py - End-user pack inspector, asymmetric NVMe placement planner,
non-destructive sidecar extractor, verifier, and Basalt CLI/config generator.

Matches jesdga95/basalt's .basalt v2/v3 container format (include/basalt/core/model_format.hpp),
validated BASALTPL/BASALTXS sidecar headers (include/basalt/core/sidecar.hpp), and
basalt_config.json v2 schema (docs/configuration/basalt_config.schema.json).

Zero external dependencies (Python 3.10+ stdlib only). Source .basalt packs are
strictly opened read-only and never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# --- .basalt container format (include/basalt/core/model_format.hpp) ---
BASALT_MAGIC = b"BASALTMF"
BASALT_HEADER = struct.Struct("<8sIIQBB6s32s")   # 64 B
BASALT_ENTRY = struct.Struct("<64sQQ32sB15s")    # 128 B
BASALT_PART = struct.Struct("<Q32s")             # 40 B
BASALT_HEADER_BYTES = 64 << 10
FIRST_PART_SUFFIX = "-01.basalt"

# --- Validated sidecar formats (include/basalt/core/sidecar.hpp) ---
SIDECAR_VERSION = 1
SIDECAR_ALIGN = 4096
MAX_SIDECAR_EXTENTS = 65536
PLE_MAGIC = b"BASALTPL"
PLE_HEADER = struct.Struct("<8sIIQQQQ32s")        # 80 B
XS_MAGIC = b"BASALTXS"
XS_HEADER = struct.Struct("<8sIIQQ32s")          # 64 B
XS_EXTENT = struct.Struct("<QQQ")                # 24 B

COPY_CHUNK = 4 << 20                             # 4 MiB streaming copy buffer
GIB = 1 << 30
MIB = 1 << 20


def _align_up(n: int, align: int = SIDECAR_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _align_down(n: int, align: int = SIDECAR_ALIGN) -> int:
    return (n // align) * align


def _fmt_gib(nbytes: int) -> str:
    return f"{nbytes / GIB:.2f} GiB"


def _part_path(first_path: Path, part_idx: int) -> Path:
    if part_idx == 0:
        return first_path
    s = str(first_path)
    if not s.endswith(FIRST_PART_SUFFIX):
        raise ValueError(f"Multi-part pack does not end with {FIRST_PART_SUFFIX}: {first_path.name}")
    return Path(f"{s[:-len(FIRST_PART_SUFFIX)]}-{part_idx + 1:02d}.basalt")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class SectionInfo:
    name: str
    part: int
    file_path: str
    offset: int
    size: int
    sha256_hex: str


@dataclass
class PleInfo:
    source: str                 # "engram" or "gguf:per_layer_token_embd.weight"
    file_path: str
    abs_offset: int
    size: int
    n_rows: int
    row_bytes: int
    dtype: str
    sha256_hex: str | None      # present for `engram` section; None for tensor inside `gguf`
    aligned_4096: bool


@dataclass
class ExpertsInfo:
    file_path: str
    abs_offset: int
    size: int
    sha256_hex: str
    aligned_4096: bool
    n_layers: int | None = None
    est_slab_bytes: int | None = None


@dataclass
class PackInspection:
    path: str
    version: int
    parts: int
    total_pack_bytes: int
    model_name: str
    arch: str
    sections: dict[str, SectionInfo]
    experts: ExpertsInfo | None
    ple: PleInfo | None


@dataclass
class DriveInfo:
    path: str
    mount_root: str
    device_id: str
    total_bytes: int
    free_bytes: int
    fs_type: str = "unknown"
    media_type: str = "Unknown"   # NVMe, SSD, HDD, Unknown
    is_hdd: bool = False
    bw_gbps: float | None = None
    ple_p50_us: float | None = None


# ---------------------------------------------------------------------------
# 1. Read-only .basalt pack inspector
# ---------------------------------------------------------------------------

def _parse_experts_layout(raw_text: str) -> tuple[int | None, int | None]:
    """Parse `experts.layout` (`layer ... offset blob_bytes`) to count layers and mean expert blob size."""
    layers: set[int] = set()
    sizes: list[int] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        nums = [int(t) for t in toks if re.fullmatch(r"\d+", t)]
        if len(nums) >= 3:
            layers.add(nums[0])
            blob_bytes = nums[-1]
            if blob_bytes >= 4096:
                sizes.append(blob_bytes)
    n_layers = len(layers) if layers else None
    est_slab = int(sum(sizes) / len(sizes)) if sizes else None
    return n_layers, est_slab


def inspect_basalt_pack(pack_path: str | Path) -> PackInspection:
    """Inspect a .basalt v2/v3 file strictly read-only."""
    p = Path(pack_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Pack file not found: {p}")
    actual_size = p.stat().st_size
    if actual_size < BASALT_HEADER.size:
        raise ValueError(f"File too small to be a .basalt pack: {p}")

    with open(p, "rb") as f:
        hdr_bytes = f.read(BASALT_HEADER_BYTES)
    magic, version, n_sections, file_bytes, part, extra_parts, _res, _pack_id = BASALT_HEADER.unpack_from(hdr_bytes, 0)
    if magic != BASALT_MAGIC:
        raise ValueError(f"Not a .basalt pack (bad magic {magic!r}): {p}")
    if version not in (2, 3):
        raise ValueError(f"Unsupported .basalt version {version}: {p}")
    if part != 0:
        raise ValueError(f"Pass part 1 (-01.basalt), not part {part + 1}: {p}")
    if file_bytes != actual_size:
        raise ValueError(f"Pack appears truncated ({actual_size} B on disk vs {file_bytes} B in header): {p}")

    total_pack_bytes = actual_size
    pos = BASALT_HEADER.size
    sections: dict[str, SectionInfo] = {}
    for _ in range(n_sections):
        raw_name, off, sz, digest, sec_part, _sres = BASALT_ENTRY.unpack_from(hdr_bytes, pos)
        pos += BASALT_ENTRY.size
        name = raw_name.split(b"\0", 1)[0].decode("utf-8", errors="replace")
        sec_file = _part_path(p, sec_part)
        sections[name] = SectionInfo(
            name=name,
            part=sec_part,
            file_path=str(sec_file),
            offset=off,
            size=sz,
            sha256_hex=digest.hex(),
        )

    for idx in range(extra_parts):
        p_bytes, _p_id = BASALT_PART.unpack_from(hdr_bytes, pos)
        pos += BASALT_PART.size
        total_pack_bytes += p_bytes

    meta: dict[str, Any] = {}
    if "meta" in sections:
        ms = sections["meta"]
        with open(ms.file_path, "rb") as f:
            f.seek(ms.offset)
            meta = json.loads(f.read(ms.size).decode("utf-8"))

    gguf_kv = meta.get("gguf_kv", {}) if isinstance(meta, dict) else {}
    arch = str(meta.get("arch") or gguf_kv.get("general.architecture") or "unknown")
    model_name = str(meta.get("name") or gguf_kv.get("general.name") or p.stem)

    # Experts section
    experts_info: ExpertsInfo | None = None
    if "experts" in sections:
        es = sections["experts"]
        n_layers: int | None = None
        est_slab: int | None = None
        if "experts.layout" in sections and sections["experts.layout"].size <= (16 << 20):
            ls = sections["experts.layout"]
            try:
                with open(ls.file_path, "rb") as f:
                    f.seek(ls.offset)
                    txt = f.read(ls.size).decode("utf-8", errors="replace")
                n_layers, est_slab = _parse_experts_layout(txt)
            except OSError:
                pass
        experts_info = ExpertsInfo(
            file_path=es.file_path,
            abs_offset=es.offset,
            size=es.size,
            sha256_hex=es.sha256_hex,
            aligned_4096=(es.offset % SIDECAR_ALIGN == 0),
            n_layers=n_layers,
            est_slab_bytes=est_slab,
        )

    # PLE / Engram table detection (both dedicated `engram` section and `gguf` PLE tensor)
    ple_info: PleInfo | None = None
    if "engram" in sections:
        ns = sections["engram"]
        engram_meta = meta.get("engram", {}) if isinstance(meta, dict) else {}
        row_bytes = int(engram_meta.get("row_bytes", 0))
        n_rows = int(engram_meta.get("n_rows", 0))
        if n_rows == 0 and row_bytes > 0:
            n_rows = ns.size // row_bytes
        if row_bytes == 0 and n_rows > 0:
            row_bytes = ns.size // n_rows
        dtype = str(engram_meta.get("type") or engram_meta.get("type_name") or engram_meta.get("type_id") or "engram")
        ple_info = PleInfo(
            source="engram",
            file_path=ns.file_path,
            abs_offset=ns.offset,
            size=ns.size,
            n_rows=n_rows,
            row_bytes=row_bytes,
            dtype=dtype,
            sha256_hex=ns.sha256_hex,
            aligned_4096=(ns.offset % SIDECAR_ALIGN == 0),
        )
    elif "gguf" in sections and isinstance(meta.get("tensors"), dict):
        tensors = meta["tensors"]
        for tname in ("per_layer_token_embd.weight", "ple.weight"):
            if tname in tensors:
                t = tensors[tname]
                gs = sections["gguf"]
                t_off = int(t["offset"])
                t_size = int(t.get("bytes", t.get("size", 0)))
                shape = t.get("shape", [])
                n_rows = int(shape[1]) if isinstance(shape, list) and len(shape) >= 2 else 0
                row_bytes = (t_size // n_rows) if n_rows > 0 else 0
                abs_off = gs.offset + t_off
                ple_info = PleInfo(
                    source=f"gguf:{tname}",
                    file_path=gs.file_path,
                    abs_offset=abs_off,
                    size=t_size,
                    n_rows=n_rows,
                    row_bytes=row_bytes,
                    dtype=str(t.get("type", "unknown")),
                    sha256_hex=None,
                    aligned_4096=(abs_off % SIDECAR_ALIGN == 0),
                )
                break

    return PackInspection(
        path=str(p),
        version=version,
        parts=1 + extra_parts,
        total_pack_bytes=total_pack_bytes,
        model_name=model_name,
        arch=arch,
        sections=sections,
        experts=experts_info,
        ple=ple_info,
    )


# ---------------------------------------------------------------------------
# 2. Cross-platform drive discovery & media classification (read-only)
# ---------------------------------------------------------------------------

def _windows_drive_media_map() -> dict[str, tuple[str, bool]]:
    """Query Windows CIM (read-only) for drive letter -> (media_type, is_hdd). Safe fallback on failure."""
    ps_exe = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not ps_exe:
        return {}
    script = (
        "Get-Partition | Where-Object { $_.DriveLetter } | ForEach-Object { "
        "$d = Get-Disk -Number $_.DiskNumber -ErrorAction SilentlyContinue; "
        "$p = Get-PhysicalDisk -ErrorAction SilentlyContinue | Where-Object { $_.DeviceId -eq [string]$_.DiskNumber }; "
        "$pd = Get-PhysicalDisk -ErrorAction SilentlyContinue | Where-Object { [int]$_.DeviceId -eq $d.Number } | Select-Object -First 1; "
        "[PSCustomObject]@{ Letter=$_.DriveLetter; Bus=$d.BusType; Media=$pd.MediaType } } | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-Command", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        raw = json.loads(proc.stdout)
        items = raw if isinstance(raw, list) else [raw]
        out: dict[str, tuple[str, bool]] = {}
        for item in items:
            letter = str(item.get("Letter") or "").upper()
            if not letter:
                continue
            bus = str(item.get("Bus") or "")
            media = str(item.get("Media") or "")
            is_hdd = ("HDD" in media.upper()) or (media == "3")
            if "NVME" in bus.upper() or bus == "17":
                label = "NVMe"
            elif is_hdd:
                label = "HDD"
            elif "SSD" in media.upper() or media == "4":
                label = "SSD"
            else:
                label = bus or media or "Unknown"
            out[letter] = (label, is_hdd)
        return out
    except Exception:
        return {}


def _linux_block_media(dev_path: str) -> tuple[str, bool]:
    """Classify a Linux block device via /sys/block/*/queue/rotational."""
    base = Path(dev_path).name
    # Strip partition suffixes: nvme0n1p2 -> nvme0n1, sda1 -> sda
    m_nvme = re.match(r"^(nvme\d+n\d+)", base)
    if m_nvme:
        parent = m_nvme.group(1)
        rot_file = Path(f"/sys/block/{parent}/queue/rotational")
        if rot_file.is_file() and rot_file.read_text().strip() == "1":
            return "HDD", True
        return "NVMe", False
    m_sd = re.match(r"^([a-z]+)\d*$", base)
    if m_sd:
        parent = m_sd.group(1)
        rot_file = Path(f"/sys/block/{parent}/queue/rotational")
        if rot_file.is_file():
            val = rot_file.read_text().strip()
            return ("HDD", True) if val == "1" else ("SSD", False)
    return "Unknown", False


def _linux_mount_for(path: Path) -> tuple[str, str, str]:
    """Return (mount_root, device, fs_type) for `path` from /proc/mounts."""
    resolved = str(path.resolve())
    best = ("/", "", "unknown")
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                dev, mnt, fstype = parts[0], parts[1].replace("\\040", " "), parts[2]
                if resolved == mnt or resolved.startswith(mnt.rstrip("/") + "/"):
                    if len(mnt) >= len(best[0]):
                        best = (mnt, dev, fstype)
    except OSError:
        pass
    return best


def inspect_drive(dir_path: str | Path, win_media_cache: dict[str, tuple[str, bool]] | None = None) -> DriveInfo:
    p = Path(dir_path).resolve()
    target = p if p.is_dir() else p.parent
    usage = shutil.disk_usage(target)
    st = os.stat(target)

    if os.name == "nt":
        drive_root = p.drive.upper() or str(target)[:2].upper()
        letter = drive_root.rstrip(":")
        media_map = win_media_cache if win_media_cache is not None else _windows_drive_media_map()
        media, is_hdd = media_map.get(letter, ("Unknown", False))
        return DriveInfo(
            path=str(target),
            mount_root=drive_root + "\\",
            device_id=drive_root,
            total_bytes=usage.total,
            free_bytes=usage.free,
            fs_type="ntfs",
            media_type=media,
            is_hdd=is_hdd,
        )

    mnt, dev, fstype = _linux_mount_for(target)
    media, is_hdd = ("Unknown", False)
    # WSL2 /mnt/<letter> mounted via 9p/drvfs
    m_wsl = re.match(r"^/mnt/([a-zA-Z])(?:/|$)", str(target))
    if fstype in ("9p", "drvfs") and m_wsl:
        letter = m_wsl.group(1).upper()
        media_map = win_media_cache if win_media_cache is not None else _windows_drive_media_map()
        media, is_hdd = media_map.get(letter, ("Unknown", False))
        dev_id = f"win:{letter}:"
    elif dev.startswith("/dev/"):
        media, is_hdd = _linux_block_media(dev)
        dev_id = f"dev:{st.st_dev}"
    else:
        dev_id = f"dev:{st.st_dev}"

    return DriveInfo(
        path=str(target),
        mount_root=mnt,
        device_id=dev_id,
        total_bytes=usage.total,
        free_bytes=usage.free,
        fs_type=fstype,
        media_type=media,
        is_hdd=is_hdd,
    )


def get_system_ram_bytes() -> int | None:
    if os.name == "posix" and Path("/proc/meminfo").is_file():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb * 1024
        except OSError:
            pass
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            pass
    return None


# ---------------------------------------------------------------------------
# 3. Sidecar extraction (BASALTPL & BASALTXS) — read-only on source pack!
# ---------------------------------------------------------------------------

def plan_strided_extents(
    section_bytes: int,
    coverage_fraction: float,
    extent_bytes: int = 4 * MIB,
    *,
    phase_index: int = 0,
    num_phases: int = 1,
) -> list[tuple[int, int]]:
    """Build sorted, disjoint, 4096-aligned (section_offset, length) extents covering
    approximately `coverage_fraction` of `section_bytes` evenly across the section,
    capped at MAX_SIDECAR_EXTENTS.

    When creating partial sidecars across `num_phases > 1` secondary drives (e.g.
    3-4 NVMe boards or server arrays), pass distinct `phase_index` in
    `[0, num_phases)` to stagger block selection and maximize union coverage."""
    if num_phases < 1 or not (0 <= phase_index < num_phases):
        raise ValueError(f"invalid phase_index={phase_index} for num_phases={num_phases}")
    aligned_total = _align_down(section_bytes, SIDECAR_ALIGN)
    if aligned_total == 0 or coverage_fraction <= 0.0:
        return []
    frac = min(1.0, max(0.0, coverage_fraction))
    if frac >= 0.999:
        return [(0, aligned_total)]

    ext_sz = max(SIDECAR_ALIGN, _align_down(extent_bytes, SIDECAR_ALIGN))
    total_blocks = aligned_total // ext_sz
    if total_blocks == 0:
        target = _align_down(int(aligned_total * frac), SIDECAR_ALIGN)
        if target < SIDECAR_ALIGN:
            return []
        start = _align_down(phase_index * aligned_total // num_phases, SIDECAR_ALIGN)
        end = start + target
        if end <= aligned_total:
            return [(start, target)]
        return [(0, end - aligned_total), (start, aligned_total - start)]

    want_blocks = max(1, min(total_blocks, int(round(total_blocks * frac))))
    # Coalesce block size if resulting extent count would exceed MAX_SIDECAR_EXTENTS
    while want_blocks > MAX_SIDECAR_EXTENTS:
        ext_sz *= 2
        total_blocks = max(1, aligned_total // ext_sz)
        want_blocks = max(1, min(total_blocks, int(round(total_blocks * frac))))

    # Interleave the phases before rounding. Rounding a phase shift separately can put two
    # drives on exactly the same blocks when the section does not divide evenly.
    chosen = ((k * num_phases + phase_index) * total_blocks // (want_blocks * num_phases) for k in range(want_blocks))

    extents: list[tuple[int, int]] = []
    for idx in chosen:
        off = idx * ext_sz
        length = min(ext_sz, aligned_total - off)
        length = _align_down(length, SIDECAR_ALIGN)
        if length == 0:
            continue
        if extents and extents[-1][0] + extents[-1][1] == off:
            extents[-1] = (extents[-1][0], extents[-1][1] + length)
        else:
            extents.append((off, length))
    return extents


def _check_existing_ple_sidecar(out_path: Path, ple: PleInfo) -> tuple[bool, str]:
    if not out_path.is_file():
        return False, "not found"
    fsz = out_path.stat().st_size
    if fsz < PLE_HEADER.size:
        return False, "too small"
    with open(out_path, "rb") as f:
        hdr = f.read(PLE_HEADER.size)
        magic, ver, res, row_b, n_rows, data_off, data_b, digest = PLE_HEADER.unpack(hdr)
        if magic != PLE_MAGIC or ver != SIDECAR_VERSION or res != 0:
            return False, "bad BASALTPL header"
        if row_b != ple.row_bytes or n_rows != ple.n_rows or data_b != ple.size:
            return False, f"geometry mismatch ({n_rows}x{row_b} vs {ple.n_rows}x{ple.row_bytes})"
        if data_off < SIDECAR_ALIGN or (data_off % SIDECAR_ALIGN) != 0 or data_off + data_b > fsz:
            return False, "unaligned or truncated"
        if ple.sha256_hex and digest.hex() != ple.sha256_hex:
            return False, "header SHA-256 mismatch"
        f.seek(data_off)
        h = hashlib.sha256()
        left = data_b
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                return False, "unexpected EOF"
            h.update(chunk)
            left -= len(chunk)
        if h.digest() != digest:
            return False, "payload SHA-256 mismatch against header"
    return True, "ok"


def _pack_part_paths(pack: PackInspection) -> list[Path]:
    first = Path(pack.path)
    if pack.parts <= 1:
        return [first]
    return [_part_path(first, i) for i in range(pack.parts)]


def _validate_output_path(pack: PackInspection, out_path: Path) -> Path:
    """Resolve sidecar output path and refuse overwriting any file belonging to the source pack."""
    resolved = out_path.resolve()
    parts = _pack_part_paths(pack)
    tmp = resolved.with_suffix(resolved.suffix + ".part")
    for cand in (out_path, resolved, tmp):
        if cand.exists() and any(os.path.samefile(cand, p) for p in parts if p.exists()):
            raise ValueError(f"{out_path}: output path is part of the source pack")
    return resolved


def extract_ple_sidecar(
    pack: PackInspection,
    out_path: Path,
    *,
    dry_run: bool = True,
    resume: bool = False,
    reserve_free_bytes: int = 15 * GIB,
) -> dict[str, Any]:
    if pack.ple is None:
        raise ValueError(f"Pack has no PLE or Engram table: {pack.path}")
    ple = pack.ple
    padded_payload = _align_up(ple.size, SIDECAR_ALIGN)
    required_bytes = SIDECAR_ALIGN + padded_payload

    out_path = _validate_output_path(pack, out_path)
    usage = shutil.disk_usage(out_path.parent)
    existing_size = out_path.stat().st_size if out_path.is_file() else 0
    if resume and out_path.is_file():
        ok, _ = _check_existing_ple_sidecar(out_path, ple)
        if ok:
            return {
                "kind": "BASALTPL",
                "output": str(out_path),
                "status": "skipped_verified_resume",
                "bytes": out_path.stat().st_size,
                "n_rows": ple.n_rows,
                "row_bytes": ple.row_bytes,
            }

    if usage.free + existing_size - required_bytes < reserve_free_bytes:
        raise RuntimeError(
            f"Refusing PLE extraction to {out_path}: needs {_fmt_gib(required_bytes)} plus "
            f"{_fmt_gib(reserve_free_bytes)} reserve headroom, only {_fmt_gib(usage.free)} free."
        )

    info = {
        "kind": "BASALTPL",
        "source": ple.source,
        "output": str(out_path),
        "bytes": required_bytes,
        "n_rows": ple.n_rows,
        "row_bytes": ple.row_bytes,
        "dry_run": dry_run,
    }
    if dry_run:
        info["status"] = "dry_run"
        return info

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    h = hashlib.sha256()
    try:
        with open(ple.file_path, "rb") as src, open(tmp_path, "wb") as dst:
            # Placeholder 4096-byte header page
            dst.write(b"\0" * SIDECAR_ALIGN)
            src.seek(ple.abs_offset)
            left = ple.size
            while left > 0:
                chunk = src.read(min(COPY_CHUNK, left))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading PLE table from {ple.file_path}")
                h.update(chunk)
                dst.write(chunk)
                left -= len(chunk)
            pad = padded_payload - ple.size
            if pad:
                dst.write(b"\0" * pad)
            digest = h.digest()
            if ple.sha256_hex and digest.hex() != ple.sha256_hex:
                raise ValueError(
                    f"Source PLE digest mismatch (computed {digest.hex()[:16]} vs header {ple.sha256_hex[:16]})"
                )
            hdr = PLE_HEADER.pack(
                PLE_MAGIC,
                SIDECAR_VERSION,
                0,
                ple.row_bytes,
                ple.n_rows,
                SIDECAR_ALIGN,
                ple.size,
                digest,
            )
            dst.seek(0)
            dst.write(hdr)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    info["status"] = "written_verified"
    info["sha256"] = h.hexdigest()
    return info


def extract_expert_sidecar(
    pack: PackInspection,
    out_path: Path,
    coverage_fraction: float,
    *,
    extent_bytes: int = 4 * MIB,
    phase_index: int = 0,
    num_phases: int = 1,
    dry_run: bool = True,
    resume: bool = False,
    reserve_free_bytes: int = 15 * GIB,
) -> dict[str, Any]:
    if pack.experts is None:
        raise ValueError(f"Pack has no `experts` section: {pack.path}")
    exp = pack.experts
    extents = plan_strided_extents(
        exp.size,
        coverage_fraction,
        extent_bytes=extent_bytes,
        phase_index=phase_index,
        num_phases=num_phases,
    )
    if not extents:
        raise ValueError("Computed empty extent list (coverage_fraction too small for section size)")

    table_bytes = len(extents) * XS_EXTENT.size
    data_offset = _align_up(XS_HEADER.size + table_bytes, SIDECAR_ALIGN)
    payload_bytes = sum(length for _, length in extents)
    required_bytes = data_offset + payload_bytes

    out_path = _validate_output_path(pack, out_path)
    if resume and out_path.is_file():
        v = verify_expert_sidecar(pack, out_path, check_bytes=True)
        if v["ok"]:
            return {
                "kind": "BASALTXS",
                "output": str(out_path),
                "status": "skipped_verified_resume",
                "bytes": out_path.stat().st_size,
                "n_extents": v["n_extents"],
                "coverage_pct": round(100.0 * v["covered_bytes"] / exp.size, 2),
            }

    usage = shutil.disk_usage(out_path.parent)
    existing_size = out_path.stat().st_size if out_path.is_file() else 0
    if usage.free + existing_size - required_bytes < reserve_free_bytes:
        raise RuntimeError(
            f"Refusing BASALTXS extraction to {out_path}: needs {_fmt_gib(required_bytes)} plus "
            f"{_fmt_gib(reserve_free_bytes)} reserve headroom, only {_fmt_gib(usage.free)} free."
        )

    info = {
        "kind": "BASALTXS",
        "output": str(out_path),
        "bytes": required_bytes,
        "covered_bytes": payload_bytes,
        "coverage_pct": round(100.0 * payload_bytes / exp.size, 2),
        "n_extents": len(extents),
        "data_offset": data_offset,
        "dry_run": dry_run,
    }
    if dry_run:
        info["status"] = "dry_run"
        return info

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    sec_sha = bytes.fromhex(exp.sha256_hex)
    h_sidecar = hashlib.sha256()
    try:
        cur_local = data_offset
        packed_extents = bytearray()
        for sec_off, length in extents:
            packed_extents += XS_EXTENT.pack(sec_off, length, cur_local)
            cur_local += length
        hdr = XS_HEADER.pack(XS_MAGIC, SIDECAR_VERSION, len(extents), exp.size, data_offset, sec_sha)
        head_blob = hdr + bytes(packed_extents)
        head_blob += b"\0" * (data_offset - len(head_blob))

        with open(exp.file_path, "rb") as src, open(tmp_path, "wb") as dst:
            dst.write(head_blob)
            for sec_off, length in extents:
                src.seek(exp.abs_offset + sec_off)
                left = length
                while left > 0:
                    chunk = src.read(min(COPY_CHUNK, left))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading experts section from {exp.file_path}")
                    h_sidecar.update(chunk)
                    dst.write(chunk)
                    left -= len(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    info["status"] = "written_verified"
    info["payload_sha256"] = h_sidecar.hexdigest()
    return info


# ---------------------------------------------------------------------------
# 4. Sidecar verification (headers, alignment, bounds, byte-exact SHA-256)
# ---------------------------------------------------------------------------

def verify_ple_sidecar(pack: PackInspection, sidecar_path: Path, *, check_bytes: bool = True) -> dict[str, Any]:
    if pack.ple is None:
        return {"ok": False, "kind": "BASALTPL", "error": "Pack has no PLE/Engram table"}
    ple = pack.ple
    if not sidecar_path.is_file():
        return {"ok": False, "kind": "BASALTPL", "error": f"File not found: {sidecar_path}"}
    fsz = sidecar_path.stat().st_size
    if fsz < PLE_HEADER.size:
        return {"ok": False, "kind": "BASALTPL", "error": "File smaller than BASALTPL header"}
    with open(sidecar_path, "rb") as f:
        magic, ver, res, row_b, n_rows, data_off, data_b, digest = PLE_HEADER.unpack(f.read(PLE_HEADER.size))
        if magic != PLE_MAGIC or ver != SIDECAR_VERSION or res != 0:
            return {"ok": False, "kind": "BASALTPL", "error": "Invalid BASALTPL magic/version"}
        if row_b != ple.row_bytes or n_rows != ple.n_rows or data_b != ple.size:
            return {"ok": False, "kind": "BASALTPL", "error": "Geometry mismatch against pack"}
        if data_off < SIDECAR_ALIGN or (data_off % SIDECAR_ALIGN) != 0 or data_off + data_b > fsz:
            return {"ok": False, "kind": "BASALTPL", "error": "Unaligned data_offset or truncated file"}
        if ple.sha256_hex and digest.hex() != ple.sha256_hex:
            return {"ok": False, "kind": "BASALTPL", "error": "Header SHA-256 does not match pack engram section"}
        if check_bytes:
            h_sc = hashlib.sha256()
            h_src = hashlib.sha256()
            f.seek(data_off)
            with open(ple.file_path, "rb") as src:
                src.seek(ple.abs_offset)
                left = data_b
                while left > 0:
                    want = min(COPY_CHUNK, left)
                    b_sc = f.read(want)
                    b_src = src.read(want)
                    if len(b_sc) != want or b_sc != b_src:
                        return {"ok": False, "kind": "BASALTPL", "error": "Byte mismatch against source pack"}
                    h_sc.update(b_sc)
                    h_src.update(b_src)
                    left -= want
            if h_sc.digest() != digest:
                return {"ok": False, "kind": "BASALTPL", "error": "Payload SHA-256 does not match BASALTPL header"}
    return {
        "ok": True,
        "kind": "BASALTPL",
        "path": str(sidecar_path),
        "n_rows": n_rows,
        "row_bytes": row_b,
        "data_bytes": data_b,
        "sha256": digest.hex(),
    }


def verify_expert_sidecar(pack: PackInspection, sidecar_path: Path, *, check_bytes: bool = True) -> dict[str, Any]:
    if pack.experts is None:
        return {"ok": False, "kind": "BASALTXS", "error": "Pack has no experts section"}
    exp = pack.experts
    if not sidecar_path.is_file():
        return {"ok": False, "kind": "BASALTXS", "error": f"File not found: {sidecar_path}"}
    fsz = sidecar_path.stat().st_size
    if fsz < XS_HEADER.size:
        return {"ok": False, "kind": "BASALTXS", "error": "File smaller than BASALTXS header"}
    with open(sidecar_path, "rb") as f:
        magic, ver, n_ext, src_b, data_off, sec_sha = XS_HEADER.unpack(f.read(XS_HEADER.size))
        if magic != XS_MAGIC or ver != SIDECAR_VERSION:
            return {"ok": False, "kind": "BASALTXS", "error": "Invalid BASALTXS magic/version"}
        if n_ext == 0 or n_ext > MAX_SIDECAR_EXTENTS:
            return {"ok": False, "kind": "BASALTXS", "error": f"Invalid extent count: {n_ext}"}
        if data_off < SIDECAR_ALIGN or (data_off % SIDECAR_ALIGN) != 0 or data_off > fsz:
            return {"ok": False, "kind": "BASALTXS", "error": "Invalid or unaligned data_offset"}
        if src_b != exp.size:
            return {"ok": False, "kind": "BASALTXS", "error": f"source_bytes mismatch ({src_b} vs {exp.size})"}
        if sec_sha.hex() != exp.sha256_hex:
            return {"ok": False, "kind": "BASALTXS", "error": "section_sha256 does not match source pack"}
        raw_tbl = f.read(n_ext * XS_EXTENT.size)
        if len(raw_tbl) != n_ext * XS_EXTENT.size:
            return {"ok": False, "kind": "BASALTXS", "error": "Truncated extent table"}
        prev_end = 0
        covered = 0
        extents: list[tuple[int, int, int]] = []
        for i in range(n_ext):
            s_off, length, l_off = XS_EXTENT.unpack_from(raw_tbl, i * XS_EXTENT.size)
            if length == 0 or (s_off % SIDECAR_ALIGN) or (length % SIDECAR_ALIGN) or (l_off % SIDECAR_ALIGN):
                return {"ok": False, "kind": "BASALTXS", "error": f"Extent {i} not 4096-aligned"}
            if i > 0 and s_off < prev_end:
                return {"ok": False, "kind": "BASALTXS", "error": f"Extent {i} out of order or overlapping"}
            if s_off + length > exp.size or l_off < data_off or l_off + length > fsz:
                return {"ok": False, "kind": "BASALTXS", "error": f"Extent {i} out of bounds"}
            prev_end = s_off + length
            covered += length
            extents.append((s_off, length, l_off))

        if check_bytes:
            with open(exp.file_path, "rb") as src:
                for s_off, length, l_off in extents:
                    f.seek(l_off)
                    src.seek(exp.abs_offset + s_off)
                    left = length
                    while left > 0:
                        want = min(COPY_CHUNK, left)
                        if f.read(want) != src.read(want):
                            return {"ok": False, "kind": "BASALTXS", "error": f"Byte mismatch at section offset {s_off}"}
                        left -= want
    return {
        "ok": True,
        "kind": "BASALTXS",
        "path": str(sidecar_path),
        "n_extents": n_ext,
        "covered_bytes": covered,
        "coverage_pct": round(100.0 * covered / exp.size, 2),
        "section_sha256": sec_sha.hex(),
    }


# ---------------------------------------------------------------------------
# 5. Placement planner & CLI / basalt_config.json v2 generator
# ---------------------------------------------------------------------------

def _apply_probe_json(drives: list[DriveInfo], probe_json_path: str | None) -> bool:
    if not probe_json_path:
        return False
    data = json.loads(Path(probe_json_path).read_text(encoding="utf-8"))
    by_dir = {str(Path(d["dir"]).resolve()): d for d in data.get("drives", [])}
    matched = False
    for drv in drives:
        key = str(Path(drv.path).resolve())
        rec = by_dir.get(key)
        if rec is None:
            # Match by mount root if probe dir was a subdirectory on the same drive
            for pdir, cand in by_dir.items():
                if Path(pdir).drive.upper() == Path(drv.path).drive.upper() and os.name == "nt":
                    rec = cand
                    break
        if rec is not None:
            drv.bw_gbps = float(rec["bw_gbps"])
            drv.ple_p50_us = float(rec.get("ple_p50_us", 0.0))
            matched = True
    return matched


def build_placement_plan(
    pack: PackInspection,
    *,
    primary_drive: DriveInfo,
    candidate_drives: list[DriveInfo],
    reserve_free_gb: float = 15.0,
    split_ratio: str = "auto",
    ple_drive_arg: str = "auto",
    spill_drive_arg: str = "auto",
    target_max_context: int | None = None,
    prefetch_mode: str = "auto",
    allow_hdd: bool = False,
    probed: bool = False,
) -> dict[str, Any]:
    reserve_bytes = int(max(0.0, reserve_free_gb) * GIB)
    warnings: list[str] = []
    errors: list[str] = []

    if primary_drive.is_hdd and not allow_hdd:
        warnings.append(
            f"Primary pack resides on rotational HDD ({primary_drive.path}); expect severe streaming stalls unless moved to NVMe/SSD."
        )
    if not probed:
        warnings.append(
            "No --probe-json supplied: bandwidth weights default to free-space/equal heuristic. "
            "Run `python3 asym_planner.py probe <dir1> <dir2> --out probe.json` for exact minimax weights."
        )

    # Filter secondary drives (distinct device_id from primary where possible)
    all_by_path = {str(Path(d.path).resolve()): d for d in [primary_drive, *candidate_drives]}
    distinct_secondaries = [d for d in candidate_drives if d.device_id != primary_drive.device_id]

    def _validate_hot_drive(d: DriveInfo, role: str) -> bool:
        if d.is_hdd and not allow_hdd:
            errors.append(
                f"Refusing to place {role} on rotational HDD ({d.path}, media={d.media_type}). "
                "Use an NVMe/SSD drive or pass --allow-hdd explicitly."
            )
            return False
        if d.device_id == primary_drive.device_id:
            warnings.append(
                f"{role} target ({d.path}) shares the same underlying volume as the primary pack ({primary_drive.path}); "
                "this provides zero physical queue isolation or bandwidth addition."
            )
        return True

    # Track remaining usable free space per drive device_id
    usable_free: dict[str, int] = {}
    for d in [primary_drive, *candidate_drives]:
        usable_free[d.device_id] = max(0, d.free_bytes - reserve_bytes)

    stem = Path(pack.path).stem
    ple_plan: dict[str, Any] | None = None
    spill_plans: list[dict[str, Any]] = []

    # Step A: Isolate PLE / Engram sidecar (highest ROI: eliminates 4 KiB HoL blocking)
    if pack.ple is not None and ple_drive_arg != "none":
        ple_need = SIDECAR_ALIGN + _align_up(pack.ple.size, SIDECAR_ALIGN)
        chosen_ple: DriveInfo | None = None
        if ple_drive_arg == "auto":
            # Prefer non-HDD secondary drive with lowest 4 KiB latency (or smallest fitting secondary NVMe)
            eligible = [
                d for d in distinct_secondaries
                if (not d.is_hdd or allow_hdd) and usable_free.get(d.device_id, 0) >= ple_need
            ]
            eligible.sort(key=lambda d: (d.ple_p50_us if d.ple_p50_us is not None else 1e9, d.free_bytes))
            if eligible:
                chosen_ple = eligible[0]
            else:
                warnings.append(
                    f"PLE/Engram table requires {_fmt_gib(ple_need)} (plus {reserve_free_gb:.1f} GiB reserve); "
                    "no separate NVMe drive has enough free space to isolate --ple-path."
                )
        else:
            key = str(Path(ple_drive_arg).resolve())
            chosen_ple = all_by_path.get(key) or inspect_drive(ple_drive_arg)
            usable_free.setdefault(chosen_ple.device_id, max(0, chosen_ple.free_bytes - reserve_bytes))
            if not _validate_hot_drive(chosen_ple, "PLE sidecar (--ple-path)"):
                chosen_ple = None
            elif usable_free[chosen_ple.device_id] < ple_need:
                errors.append(
                    f"PLE target {chosen_ple.path} needs {_fmt_gib(ple_need)} + {reserve_free_gb:.1f} GiB reserve, "
                    f"but only {_fmt_gib(chosen_ple.free_bytes)} free."
                )
                chosen_ple = None

        if chosen_ple is not None:
            ple_out = str(Path(chosen_ple.path) / f"{stem}.ple.basaltpl")
            usable_free[chosen_ple.device_id] -= ple_need
            ple_plan = {
                "drive": chosen_ple.path,
                "media_type": chosen_ple.media_type,
                "sidecar_path": ple_out,
                "bytes": ple_need,
                "source": pack.ple.source,
                "n_rows": pack.ple.n_rows,
                "row_bytes": pack.ple.row_bytes,
            }

    # Step B: Weighted multi-drive BASALTXS expert-spill sidecars
    if pack.experts is not None and spill_drive_arg != "none":
        target_spill_drives: list[DriveInfo] = []
        if spill_drive_arg == "auto":
            target_spill_drives = [
                d for d in distinct_secondaries
                if (not d.is_hdd or allow_hdd) and usable_free.get(d.device_id, 0) >= (256 * MIB)
            ]
        else:
            for item in [x.strip() for x in spill_drive_arg.split(",") if x.strip()]:
                key = str(Path(item).resolve())
                d = all_by_path.get(key) or inspect_drive(item)
                usable_free.setdefault(d.device_id, max(0, d.free_bytes - reserve_bytes))
                if _validate_hot_drive(d, "expert spill sidecar (--expert-spill-path)"):
                    target_spill_drives.append(d)

        if target_spill_drives:
            bw_primary = primary_drive.bw_gbps or 1.0
            bw_secs = [d.bw_gbps or 1.0 for d in target_spill_drives]
            bw_total = bw_primary + sum(bw_secs)

            user_ratio: float | None = None
            if split_ratio != "auto":
                user_ratio = float(split_ratio)
                if not (0.0 < user_ratio <= 1.0):
                    raise ValueError(f"--split-ratio must be 'auto' or in (0, 1], got {split_ratio}")

            n_sec = len(target_spill_drives)
            for idx, (d, b_sec) in enumerate(zip(target_spill_drives, bw_secs)):
                avail = usable_free.get(d.device_id, 0)
                if avail < 64 * MIB:
                    warnings.append(
                        f"Skipping expert spill on {d.path}: only {_fmt_gib(avail)} usable after PLE + reserve headroom."
                    )
                    continue
                minimax_share = b_sec / bw_total
                desired_frac = user_ratio if user_ratio is not None else minimax_share
                # Overhead budget for BASALTXS header + extent table (~2 MiB max)
                max_payload = max(0, avail - 4 * MIB)
                space_frac = min(1.0, max_payload / max(1, pack.experts.size))
                actual_frac = min(desired_frac, space_frac)
                if actual_frac < 0.02:
                    warnings.append(
                        f"Skipping expert spill on {d.path}: usable space covers <2% of experts section."
                    )
                    continue
                est_extents = plan_strided_extents(
                    pack.experts.size,
                    actual_frac,
                    phase_index=idx,
                    num_phases=n_sec,
                )
                covered = sum(l for _, l in est_extents)
                hdr_off = _align_up(XS_HEADER.size + len(est_extents) * XS_EXTENT.size, SIDECAR_ALIGN)
                sidecar_bytes = hdr_off + covered
                suffix = f".spill{idx + 1}.basaltxs" if len(target_spill_drives) > 1 else ".spill.basaltxs"
                spill_out = str(Path(d.path) / f"{stem}{suffix}")
                usable_free[d.device_id] -= sidecar_bytes
                spill_plans.append(
                    {
                        "drive": d.path,
                        "media_type": d.media_type,
                        "sidecar_path": spill_out,
                        "bytes": sidecar_bytes,
                        "covered_bytes": covered,
                        "coverage_pct": round(100.0 * covered / pack.experts.size, 2),
                        "minimax_share_pct": round(100.0 * minimax_share, 2),
                        "n_extents": len(est_extents),
                        "phase_index": idx,
                        "num_phases": n_sec,
                    }
                )

    # Pre-flight system RAM check
    ram_bytes = get_system_ram_bytes()
    ram_note = None
    if ram_bytes is not None:
        if pack.total_pack_bytes > ram_bytes:
            ram_note = (
                f"Pack ({_fmt_gib(pack.total_pack_bytes)}) exceeds system RAM ({_fmt_gib(ram_bytes)}); "
                "asymmetric NVMe streaming directly accelerates disk-backed expert/PLE tiers."
            )
        else:
            ram_note = (
                f"System RAM ({_fmt_gib(ram_bytes)}) >= pack ({_fmt_gib(pack.total_pack_bytes)}); "
                "keep --ple-io direct + --ple-path if reserving RAM for KV cache or concurrent apps."
            )

    # Build Basalt CLI argv AND Basalt v2 basalt_config.json
    cli_args: list[str] = ["basalt", "serve", "--model", pack.path]
    model_entry: dict[str, Any] = {"model": pack.path}
    engine_entry: dict[str, Any] = {}

    if pack.ple is not None:
        cli_args += ["--ple-io", "direct"]
        engine_entry["ple-io"] = "direct"
    if ple_plan is not None:
        cli_args += ["--ple-path", ple_plan["sidecar_path"]]
        model_entry["ple-path"] = ple_plan["sidecar_path"]
    if spill_plans:
        joined = ",".join(sp["sidecar_path"] for sp in spill_plans)
        cli_args += ["--expert-spill-path", joined]
        model_entry["expert-spill-path"] = joined
    if target_max_context is not None and target_max_context > 0:
        cli_args += ["--max-context", str(target_max_context)]
        model_entry["max-context"] = int(target_max_context)

    if prefetch_mode == "off":
        warnings.append(
            "Prefetch mode 'off' requested: Basalt's compute-budgeted PrefetchBudgetTracker automatically sets "
            "k_budget = 0 whenever storage bandwidth cannot hide a slab behind the layer compute shadow (zero regression)."
        )

    config_v2: dict[str, Any] = {
        "version": 2,
        "engine": engine_entry,
        "models": [model_entry],
    }

    sidecar_paths = ([ple_plan["sidecar_path"]] if ple_plan else []) + [sp["sidecar_path"] for sp in spill_plans]
    rollback_cmd = (
        ("Remove-Item " + ", ".join(f'"{p}"' for p in sidecar_paths))
        if os.name == "nt"
        else ("rm -f " + " ".join(shlex.quote(p) for p in sidecar_paths))
    ) if sidecar_paths else "# No sidecars planned; nothing to clean up."

    return {
        "ok": len(errors) == 0,
        "pack": {
            "path": pack.path,
            "model_name": pack.model_name,
            "arch": pack.arch,
            "total_pack_bytes": pack.total_pack_bytes,
            "experts_bytes": pack.experts.size if pack.experts else 0,
            "ple_bytes": pack.ple.size if pack.ple else 0,
            "ple_source": pack.ple.source if pack.ple else None,
        },
        "drives": [asdict(d) for d in [primary_drive, *candidate_drives]],
        "reserve_free_gb": reserve_free_gb,
        "prefetch_mode": prefetch_mode,
        "ple_plan": ple_plan,
        "spill_plans": spill_plans,
        "ram_note": ram_note,
        "warnings": warnings,
        "errors": errors,
        "cli_command": " ".join(shlex.quote(a) for a in cli_args),
        "basalt_config_v2": config_v2,
        "rollback_command": rollback_cmd,
    }


# ---------------------------------------------------------------------------
# 6. CLI entry point
# ---------------------------------------------------------------------------

def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_basalt_pack(args.pack)
    if args.json:
        out = asdict(info)
        print(json.dumps(out, indent=2))
        return 0
    print(f"Pack:     {info.path}")
    print(f"Model:    {info.model_name}  (arch={info.arch}, format=v{info.version}, parts={info.parts})")
    print(f"Size:     {_fmt_gib(info.total_pack_bytes)} ({info.total_pack_bytes:,} B)")
    print(f"Sections: {', '.join(info.sections.keys())}")
    if info.experts:
        e = info.experts
        extra = f", layers={e.n_layers}, est_slab={e.est_slab_bytes / MIB:.2f} MiB" if e.est_slab_bytes else ""
        print(
            f"Experts:  {_fmt_gib(e.size)} @ offset {e.abs_offset:,} "
            f"(4096-aligned={e.aligned_4096}, sha256={e.sha256_hex[:12]}...{extra})"
        )
    else:
        print("Experts:  none")
    if info.ple:
        pl = info.ple
        print(
            f"PLE/Eng:  {pl.source} — {_fmt_gib(pl.size)} @ offset {pl.abs_offset:,} "
            f"({pl.n_rows:,} rows x {pl.row_bytes} B, dtype={pl.dtype}, 4096-aligned={pl.aligned_4096})"
        )
    else:
        print("PLE/Eng:  none")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    import nvme_probe
    res = nvme_probe.run_probe(args.dirs, size_mib=args.size_mib, rounds=args.rounds, cpp_bin=args.cpp_bin)
    payload = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(payload + "\n", encoding="utf-8")
    if args.json or not args.out:
        print(payload)
    else:
        print(f"Saved probe JSON ({res['tool']}) -> {args.out}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    pack = inspect_basalt_pack(args.pack)
    win_media = _windows_drive_media_map() if (os.name == "nt" or Path("/mnt/c").exists()) else {}
    primary_drive = inspect_drive(Path(pack.path).parent, win_media_cache=win_media)

    cand_dirs: list[str] = []
    if args.drives:
        cand_dirs.extend([x.strip() for x in args.drives.split(",") if x.strip()])
    if args.ple_drive not in ("auto", "none") and args.ple_drive not in cand_dirs:
        cand_dirs.append(args.ple_drive)
    if args.spill_drive not in ("auto", "none"):
        for x in [s.strip() for s in args.spill_drive.split(",") if s.strip()]:
            if x not in cand_dirs:
                cand_dirs.append(x)

    candidates = [inspect_drive(d, win_media_cache=win_media) for d in cand_dirs]
    probed = _apply_probe_json([primary_drive, *candidates], args.probe_json)

    plan = build_placement_plan(
        pack,
        primary_drive=primary_drive,
        candidate_drives=candidates,
        reserve_free_gb=args.reserve_free_gb,
        split_ratio=args.split_ratio,
        ple_drive_arg=args.ple_drive,
        spill_drive_arg=args.spill_drive,
        target_max_context=args.target_max_context,
        prefetch_mode=args.prefetch,
        allow_hdd=args.allow_hdd,
        probed=probed,
    )

    if args.json:
        print(json.dumps(plan, indent=2))
        return 0 if plan["ok"] else 1

    if args.output_format == "json-config":
        if not plan["ok"]:
            for e in plan["errors"]:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps(plan["basalt_config_v2"], indent=2))
        return 0

    print(f"=== Basalt Asymmetric NVMe Plan: {pack.model_name} ({pack.arch}) ===")
    if plan["ram_note"]:
        print(f"RAM check:  {plan['ram_note']}")
    if plan["ple_plan"]:
        pp = plan["ple_plan"]
        print(f"PLE/Engram: {pp['sidecar_path']} ({_fmt_gib(pp['bytes'])}, {pp['media_type']})")
    else:
        print("PLE/Engram: stays in primary pack")
    if plan["spill_plans"]:
        for sp in plan["spill_plans"]:
            print(
                f"Spill XS:   {sp['sidecar_path']} ({_fmt_gib(sp['bytes'])}, "
                f"{sp['coverage_pct']:.1f}% coverage across {sp['n_extents']} extents, "
                f"minimax share {sp['minimax_share_pct']:.1f}%, {sp['media_type']})"
            )
    else:
        print("Spill XS:   none (single-drive primary path)")
    for w in plan["warnings"]:
        print(f"WARN:       {w}")
    for e in plan["errors"]:
        print(f"ERROR:      {e}")
    if plan["ok"]:
        print("\nReady-to-run command:")
        print(f"  {plan['cli_command']}")
        print("\nRollback (deletes only sidecars; source .basalt is untouched):")
        print(f"  {plan['rollback_command']}")
    return 0 if plan["ok"] else 1


def cmd_extract(args: argparse.Namespace) -> int:
    pack = inspect_basalt_pack(args.pack)
    dry_run = not args.apply
    reserve_bytes = int(max(0.0, args.reserve_free_gb) * GIB)
    results: list[dict[str, Any]] = []

    if args.ple_out:
        if not args.allow_hdd:
            d = inspect_drive(Path(args.ple_out).parent)
            if d.is_hdd:
                raise RuntimeError(f"Refusing PLE sidecar on HDD ({d.path}); pass --allow-hdd to override.")
        results.append(
            extract_ple_sidecar(
                pack,
                Path(args.ple_out),
                dry_run=dry_run,
                resume=args.resume,
                reserve_free_bytes=reserve_bytes,
            )
        )

    if args.spill_out:
        if not args.allow_hdd:
            d = inspect_drive(Path(args.spill_out).parent)
            if d.is_hdd:
                raise RuntimeError(f"Refusing BASALTXS sidecar on HDD ({d.path}); pass --allow-hdd to override.")
        results.append(
            extract_expert_sidecar(
                pack,
                Path(args.spill_out),
                coverage_fraction=args.split_ratio,
                extent_bytes=int(args.extent_mib) * MIB,
                phase_index=args.phase_index,
                num_phases=args.num_phases,
                dry_run=dry_run,
                resume=args.resume,
                reserve_free_bytes=reserve_bytes,
            )
        )

    if not results:
        raise ValueError("Specify --ple-out and/or --spill-out")

    if args.json:
        print(json.dumps({"dry_run": dry_run, "results": results}, indent=2))
    else:
        mode = "DRY-RUN (pass --apply to write)" if dry_run else "APPLIED"
        print(f"=== extract-sidecars [{mode}] ===")
        for r in results:
            print(f"  {r['kind']}: {r['output']} — {_fmt_gib(r['bytes'])} ({r['status']})")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    pack = inspect_basalt_pack(args.pack)
    checks: list[dict[str, Any]] = []
    if args.ple_sidecar:
        checks.append(verify_ple_sidecar(pack, Path(args.ple_sidecar), check_bytes=not args.header_only))
    for sp in args.spill_sidecar or []:
        checks.append(verify_expert_sidecar(pack, Path(sp), check_bytes=not args.header_only))
    if not checks:
        raise ValueError("Specify --ple-sidecar and/or --spill-sidecar")

    all_ok = all(c["ok"] for c in checks)
    if args.json:
        print(json.dumps({"ok": all_ok, "checks": checks}, indent=2))
    else:
        for c in checks:
            status = "PASS" if c["ok"] else f"FAIL ({c.get('error')})"
            print(f"  {c['kind']}: {status} — {c.get('path', '')}")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="asym_planner.py",
        description="Inspect .basalt packs, probe asymmetric NVMe drives, plan placement, and extract/verify sidecars.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .basalt pack strictly read-only")
    p_ins.add_argument("pack", help="Path to .basalt pack (part 1 for multi-part packs)")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON")
    p_ins.set_defaults(func=cmd_inspect)

    p_prb = sub.add_parser("probe", help="Measure real drive slab bandwidth & 4 KiB PLE latency")
    p_prb.add_argument("dirs", nargs="+", help="Directories on candidate drives to probe")
    p_prb.add_argument("--size-mib", type=int, default=256)
    p_prb.add_argument("--rounds", type=int, default=8)
    p_prb.add_argument("--cpp-bin", default=None, help="Path to compiled basalt_cpp_probe binary")
    p_prb.add_argument("--out", default=None, help="Save JSON output for `plan --probe-json`")
    p_prb.add_argument("--json", action="store_true")
    p_prb.set_defaults(func=cmd_probe)

    p_pln = sub.add_parser("plan", help="Compute optimal zero-wipe sidecar placement and Basalt command/config")
    p_pln.add_argument("pack", help="Path to source .basalt pack")
    p_pln.add_argument("--drives", default="", help="Comma-separated candidate directories on secondary drives")
    p_pln.add_argument("--probe-json", default=None, help="JSON output from `probe` / `nvme_probe.py`")
    p_pln.add_argument("--reserve-free-gb", type=float, default=15.0, help="Free-space headroom to keep per drive (GiB)")
    p_pln.add_argument("--split-ratio", default="auto", help="'auto' (minimax/free-space) or float in (0, 1]")
    p_pln.add_argument("--ple-drive", default="auto", help="'auto', 'none', or target directory for PLE sidecar")
    p_pln.add_argument("--spill-drive", default="auto", help="'auto', 'none', or comma-separated dirs for BASALTXS")
    p_pln.add_argument("--target-max-context", type=int, default=None, help="Optional --max-context value to emit")
    p_pln.add_argument("--prefetch", choices=("auto", "off"), default="auto", help="Prefetch guidance mode")
    p_pln.add_argument("--output-format", choices=("cli", "json-config"), default="cli")
    p_pln.add_argument("--allow-hdd", action="store_true", help="Override HDD safety block (not recommended)")
    p_pln.add_argument("--json", action="store_true", help="Emit full plan JSON")
    p_pln.set_defaults(func=cmd_plan)

    p_ext = sub.add_parser("extract-sidecars", help="Extract BASALTPL / BASALTXS sidecars (dry-run by default)")
    p_ext.add_argument("pack", help="Path to source .basalt pack (opened strictly read-only)")
    p_ext.add_argument("--ple-out", default=None, help="Output path for BASALTPL sidecar")
    p_ext.add_argument("--spill-out", default=None, help="Output path for BASALTXS sidecar")
    p_ext.add_argument("--split-ratio", type=float, default=0.35, help="Fraction of experts section to mirror (default: 0.35)")
    p_ext.add_argument("--extent-mib", type=int, default=4, help="Extent stride granularity in MiB (default: 4)")
    p_ext.add_argument("--phase-index", type=int, default=0, help="Staggered phase index in [0, num-phases) for multi-NVMe partial sidecars")
    p_ext.add_argument("--num-phases", type=int, default=1, help="Total secondary sidecar count for staggered multi-NVMe coverage")
    p_ext.add_argument("--reserve-free-gb", type=float, default=15.0, help="Free-space headroom to preserve (GiB)")
    p_ext.add_argument("--apply", action="store_true", help="Actually write sidecar files (default is dry-run)")
    p_ext.add_argument("--resume", action="store_true", help="Skip sidecars already verified on disk")
    p_ext.add_argument("--allow-hdd", action="store_true", help="Override HDD safety block")
    p_ext.add_argument("--json", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    p_ver = sub.add_parser("verify", help="Verify BASALTPL / BASALTXS headers and byte-exact SHA-256 parity")
    p_ver.add_argument("pack", help="Path to source .basalt pack")
    p_ver.add_argument("--ple-sidecar", default=None, help="Path to BASALTPL sidecar")
    p_ver.add_argument("--spill-sidecar", action="append", default=[], help="Path to BASALTXS sidecar (repeatable)")
    p_ver.add_argument("--header-only", action="store_true", help="Validate header & alignment without streaming payload")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
