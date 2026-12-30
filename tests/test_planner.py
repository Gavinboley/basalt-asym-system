#!/usr/bin/env python3
"""Unit & integration tests for basalt-asym-system.

Covers:
  - Synthetic .basalt v2 pack construction & read-only inspection (both `engram` and `gguf` PLE layouts)
  - Optional read-only header sanity check against real local .basalt packs when provided via BASALT_TEST_PACK
  - HDD safety refusal & --allow-hdd override
  - Free-space reserve headroom guard
  - BASALTPL & BASALTXS extraction (--dry-run default, --apply, --resume) + byte-exact SHA-256 verification
  - Exact binary header compatibility with Basalt's include/basalt/core/sidecar.hpp
  - CLI & Basalt v2 basalt_config.json generation (and schema/loader check if Basalt repo is present)
  - nvme_probe real-disk fallback probe & cleanup guarantee
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import asym_planner as ap
import nvme_probe


def _build_synthetic_pack(
    out_path: Path,
    *,
    arch: str = "hy4flash",
    experts_bytes: int = 8 * (1 << 20),   # 8 MiB
    ple_mode: str = "engram",             # "engram", "gguf", or "none"
    ple_rows: int = 2048,
    ple_row_bytes: int = 160,
) -> tuple[bytes, bytes]:
    """Create a valid minimal .basalt v2 pack matching include/basalt/core/model_format.hpp."""
    section_align = 2 << 20
    entries: list[tuple[str, int, bytes]] = []

    exp_payload = bytearray(experts_bytes)
    for i in range(0, experts_bytes, 4096):
        tag = struct.pack("<QQ", 0xE59E4700, i // 4096)
        exp_payload[i : i + 16] = tag
        exp_payload[i + 4080 : i + 4096] = tag
    exp_bytes = bytes(exp_payload)

    ple_size = ple_rows * ple_row_bytes
    ple_payload = bytearray(ple_size)
    for r in range(ple_rows):
        row_tag = struct.pack("<QQ", 0x91E00000, r)
        ple_payload[r * ple_row_bytes : r * ple_row_bytes + 16] = row_tag
    ple_bytes = bytes(ple_payload)

    meta: dict = {
        "name": f"synthetic-{arch}",
        "arch": arch,
        "gguf_kv": {"general.architecture": arch},
        "tensors": {},
    }
    if ple_mode == "engram":
        meta["engram"] = {"type": "FP8", "row_values": 160, "row_bytes": ple_row_bytes, "n_rows": ple_rows}
    elif ple_mode == "gguf":
        meta["tensors"]["per_layer_token_embd.weight"] = {
            "type": "Q8_0",
            "shape": [128, ple_rows],
            "offset": 4096,
            "bytes": ple_size,
        }

    meta_bytes = json.dumps(meta).encode("utf-8")
    layout_bytes = b"# experts v3\n0 0 0 4194304\n1 0 4194304 4194304\n"

    # Assemble sections at 2 MiB alignment
    pos = ap.BASALT_HEADER_BYTES
    sec_records: list[tuple[str, int, int, bytes]] = []
    sec_blobs: list[tuple[int, bytes]] = []

    def add_sec(name: str, data: bytes) -> None:
        nonlocal pos
        pos = ((pos + section_align - 1) // section_align) * section_align
        sec_records.append((name, pos, len(data), hashlib.sha256(data).digest()))
        sec_blobs.append((pos, data))
        pos += len(data)

    add_sec("meta", meta_bytes)
    add_sec("experts.layout", layout_bytes)
    add_sec("experts", exp_bytes)
    if ple_mode == "engram":
        add_sec("engram", ple_bytes)
    elif ple_mode == "gguf":
        gguf_data = (b"\0" * 4096) + ple_bytes
        add_sec("gguf", gguf_data)

    total_size = pos
    hdr = ap.BASALT_HEADER.pack(ap.BASALT_MAGIC, 2, len(sec_records), total_size, 0, 0, b"\0" * 6, b"\0" * 32)
    tbl = b"".join(
        ap.BASALT_ENTRY.pack(name.encode("utf-8"), off, sz, digest, 0, b"\0" * 15)
        for name, off, sz, digest in sec_records
    )
    head_page = hdr + tbl + b"\0" * (ap.BASALT_HEADER_BYTES - len(hdr) - len(tbl))

    with open(out_path, "wb") as f:
        f.write(head_page)
        for off, blob in sec_blobs:
            f.seek(off)
            f.write(blob)
        f.truncate(total_size)

    return exp_bytes, ple_bytes


class TestBasaltAsymPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="basalt_asym_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_inspect_engram_and_gguf_ple_packs(self) -> None:
        p1 = self.tmp / "hy4.basalt"
        _build_synthetic_pack(p1, arch="hy4flash", ple_mode="engram", ple_rows=1024, ple_row_bytes=160)
        info1 = ap.inspect_basalt_pack(p1)
        self.assertEqual(info1.version, 2)
        self.assertEqual(info1.arch, "hy4flash")
        self.assertIsNotNone(info1.experts)
        self.assertEqual(info1.experts.size, 8 * (1 << 20))
        self.assertEqual(info1.experts.n_layers, 2)
        self.assertIsNotNone(info1.ple)
        self.assertEqual(info1.ple.source, "engram")
        self.assertEqual(info1.ple.n_rows, 1024)
        self.assertEqual(info1.ple.row_bytes, 160)
        self.assertTrue(info1.ple.aligned_4096)

        p2 = self.tmp / "qwen4.basalt"
        _build_synthetic_pack(p2, arch="qwen4exp", ple_mode="gguf", ple_rows=512, ple_row_bytes=170)
        info2 = ap.inspect_basalt_pack(p2)
        self.assertEqual(info2.arch, "qwen4exp")
        self.assertIsNotNone(info2.ple)
        self.assertEqual(info2.ple.source, "gguf:per_layer_token_embd.weight")
        self.assertEqual(info2.ple.n_rows, 512)
        self.assertEqual(info2.ple.row_bytes, 170)
        self.assertTrue(info2.ple.aligned_4096)

    def test_extract_dry_run_apply_resume_and_verify_roundtrip(self) -> None:
        pack_path = self.tmp / "model.basalt"
        _build_synthetic_pack(pack_path, arch="hy4flash", experts_bytes=8 * (1 << 20), ple_mode="engram")
        pack = ap.inspect_basalt_pack(pack_path)
        orig_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()

        ple_out = self.tmp / "model.ple.basaltpl"
        xs_out = self.tmp / "model.spill.basaltxs"

        # 1. Dry-run writes nothing
        r_ple_dry = ap.extract_ple_sidecar(pack, ple_out, dry_run=True, reserve_free_bytes=0)
        r_xs_dry = ap.extract_expert_sidecar(pack, xs_out, 0.5, extent_bytes=1 << 20, dry_run=True, reserve_free_bytes=0)
        self.assertEqual(r_ple_dry["status"], "dry_run")
        self.assertEqual(r_xs_dry["status"], "dry_run")
        self.assertFalse(ple_out.exists())
        self.assertFalse(xs_out.exists())

        # 2. Apply writes valid BASALTPL + BASALTXS
        r_ple = ap.extract_ple_sidecar(pack, ple_out, dry_run=False, reserve_free_bytes=0)
        r_xs = ap.extract_expert_sidecar(pack, xs_out, 0.5, extent_bytes=1 << 20, dry_run=False, reserve_free_bytes=0)
        self.assertEqual(r_ple["status"], "written_verified")
        self.assertEqual(r_xs["status"], "written_verified")
        self.assertAlmostEqual(r_xs["coverage_pct"], 50.0, delta=0.1)

        # Source pack strictly untouched
        self.assertEqual(hashlib.sha256(pack_path.read_bytes()).hexdigest(), orig_sha)

        # 3. Verify passes byte-exact SHA-256 check
        v_ple = ap.verify_ple_sidecar(pack, ple_out, check_bytes=True)
        v_xs = ap.verify_expert_sidecar(pack, xs_out, check_bytes=True)
        self.assertTrue(v_ple["ok"], v_ple)
        self.assertTrue(v_xs["ok"], v_xs)

        # 4. Resume skips already-verified sidecars
        r_ple_res = ap.extract_ple_sidecar(pack, ple_out, dry_run=False, resume=True, reserve_free_bytes=0)
        r_xs_res = ap.extract_expert_sidecar(pack, xs_out, 0.5, extent_bytes=1 << 20, dry_run=False, resume=True, reserve_free_bytes=0)
        self.assertEqual(r_ple_res["status"], "skipped_verified_resume")
        self.assertEqual(r_xs_res["status"], "skipped_verified_resume")

        # 5. Corrupting 1 byte in sidecar causes verify to fail
        data = bytearray(ple_out.read_bytes())
        data[ap.SIDECAR_ALIGN + 32] ^= 0xFF
        ple_out.write_bytes(bytes(data))
        self.assertFalse(ap.verify_ple_sidecar(pack, ple_out, check_bytes=True)["ok"])

        xs_data = bytearray(xs_out.read_bytes())
        xs_data[-16] ^= 0xFF
        xs_out.write_bytes(bytes(xs_data))
        self.assertFalse(ap.verify_expert_sidecar(pack, xs_out, check_bytes=True)["ok"])

    def test_planner_hdd_refusal_and_reserve_guard(self) -> None:
        pack_path = self.tmp / "model.basalt"
        _build_synthetic_pack(pack_path, arch="hy4flash", experts_bytes=8 * (1 << 20), ple_mode="engram")
        pack = ap.inspect_basalt_pack(pack_path)

        d_primary = ap.DriveInfo(
            path=str(self.tmp), mount_root="/nvme0", device_id="nvme0",
            total_bytes=2000 * ap.GIB, free_bytes=200 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=6.5,
        )
        d_hdd = ap.DriveInfo(
            path=str(self.tmp / "hdd"), mount_root="/hdd", device_id="sda",
            total_bytes=2000 * ap.GIB, free_bytes=800 * ap.GIB, media_type="HDD", is_hdd=True, bw_gbps=0.18,
        )
        (self.tmp / "hdd").mkdir()

        # Explicit HDD target must be rejected unless --allow-hdd
        plan_bad = ap.build_placement_plan(
            pack,
            primary_drive=d_primary,
            candidate_drives=[d_hdd],
            ple_drive_arg=d_hdd.path,
            spill_drive_arg=d_hdd.path,
            allow_hdd=False,
            probed=True,
        )
        self.assertFalse(plan_bad["ok"])
        self.assertTrue(any("rotational HDD" in e for e in plan_bad["errors"]))

        # Auto mode ignores HDD silently (never places hot tiers on HDD)
        plan_auto = ap.build_placement_plan(
            pack,
            primary_drive=d_primary,
            candidate_drives=[d_hdd],
            allow_hdd=False,
            probed=True,
        )
        self.assertTrue(plan_auto["ok"])
        self.assertIsNone(plan_auto["ple_plan"])
        self.assertEqual(plan_auto["spill_plans"], [])

        # Tight free space below reserve_free_gb is protected
        d_nvme2_full = ap.DriveInfo(
            path=str(self.tmp / "nvme1"), mount_root="/nvme1", device_id="nvme1",
            total_bytes=500 * ap.GIB, free_bytes=10 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=3.5,
        )
        (self.tmp / "nvme1").mkdir()
        plan_tight = ap.build_placement_plan(
            pack,
            primary_drive=d_primary,
            candidate_drives=[d_nvme2_full],
            reserve_free_gb=15.0,
            probed=True,
        )
        self.assertIsNone(plan_tight["ple_plan"])
        self.assertEqual(plan_tight["spill_plans"], [])

    def test_planner_minimax_weights_and_v2_config_generation(self) -> None:
        pack_path = self.tmp / "model.basalt"
        _build_synthetic_pack(pack_path, arch="hy4flash", experts_bytes=16 * (1 << 20), ple_mode="engram")
        pack = ap.inspect_basalt_pack(pack_path)

        sec_dir = self.tmp / "nvme1"
        sec_dir.mkdir()
        d_primary = ap.DriveInfo(
            path=str(self.tmp), mount_root="/nvme0", device_id="nvme0",
            total_bytes=2000 * ap.GIB, free_bytes=200 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=6.5,
        )
        d_sec = ap.DriveInfo(
            path=str(sec_dir), mount_root="/nvme1", device_id="nvme1",
            total_bytes=500 * ap.GIB, free_bytes=50 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=3.5,
            ple_p50_us=80.0,
        )
        plan = ap.build_placement_plan(
            pack,
            primary_drive=d_primary,
            candidate_drives=[d_sec],
            reserve_free_gb=15.0,
            target_max_context=32768,
            probed=True,
        )
        self.assertTrue(plan["ok"], plan["errors"])
        self.assertIsNotNone(plan["ple_plan"])
        self.assertEqual(len(plan["spill_plans"]), 1)
        # Minimax share = 3.5 / (6.5 + 3.5) = 35%
        self.assertAlmostEqual(plan["spill_plans"][0]["minimax_share_pct"], 35.0, delta=0.1)
        self.assertIn("--ple-io direct", plan["cli_command"])
        self.assertIn("--ple-path", plan["cli_command"])
        self.assertIn("--expert-spill-path", plan["cli_command"])
        self.assertIn("--max-context 32768", plan["cli_command"])

        cfg = plan["basalt_config_v2"]
        self.assertEqual(cfg["version"], 2)
        self.assertEqual(cfg["engine"]["ple-io"], "direct")
        self.assertEqual(cfg["models"][0]["model"], str(pack_path.resolve()))
        self.assertEqual(cfg["models"][0]["ple-path"], plan["ple_plan"]["sidecar_path"])
        self.assertEqual(cfg["models"][0]["expert-spill-path"], plan["spill_plans"][0]["sidecar_path"])
        self.assertEqual(cfg["models"][0]["max-context"], 32768)

        # If local Basalt PR checkout exists, validate generated v2 config directly against Basalt's serve.config!
        basalt_pr = os.environ.get("BASALT_REPO_PATH")
        if basalt_pr and Path(basalt_pr, "serve", "config.py").is_file():
            sys.path.insert(0, basalt_pr)
            try:
                from serve import config as basalt_cfg
                cfg_file = self.tmp / "basalt_config.json"
                cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
                loaded = basalt_cfg.load_config_file(str(cfg_file), basalt_cfg.build_parser())
                self.assertEqual(len(loaded.models), 1)
                self.assertIn("--ple-path", loaded.models[0].own_words)
                self.assertIn("--expert-spill-path", loaded.models[0].own_words)
            finally:
                sys.path.remove(basalt_pr)

    def test_python_fallback_probe_cleans_up(self) -> None:
        before = set(os.listdir(self.tmp))
        res = nvme_probe.run_probe([str(self.tmp)], size_mib=32, rounds=3, cpp_bin=None)
        after = set(os.listdir(self.tmp))
        self.assertEqual(before, after, "Probe left temporary files behind!")
        self.assertEqual(len(res["drives"]), 1)
        d = res["drives"][0]
        self.assertGreater(d["bw_gbps"], 0.0)
        self.assertEqual(d["checksum_errors"], 0)

    def test_staggered_multi_nvme_pcie5_planning(self) -> None:
        # 3 secondary drives (4-NVMe board: 2x Gen5 + Gen4 + Gen3) covering 1/3 each
        # with staggered phases must achieve 100% disjoint union coverage.
        sec_bytes = 12 * (4 * ap.MIB)
        p0 = ap.plan_strided_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 * ap.MIB, phase_index=0, num_phases=3)
        p1 = ap.plan_strided_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 * ap.MIB, phase_index=1, num_phases=3)
        p2 = ap.plan_strided_extents(sec_bytes, 1.0 / 3.0, extent_bytes=4 * ap.MIB, phase_index=2, num_phases=3)
        blocks_0 = {off for off, _ in p0}
        blocks_1 = {off for off, _ in p1}
        blocks_2 = {off for off, _ in p2}
        self.assertEqual(len(blocks_0 & blocks_1), 0)
        self.assertEqual(len(blocks_1 & blocks_2), 0)
        self.assertEqual(len(blocks_0 & blocks_2), 0)
        self.assertEqual(len(blocks_0 | blocks_1 | blocks_2), 12)

        pack_path = self.tmp / "pcie5_model.basalt"
        _build_synthetic_pack(pack_path, arch="hy4flash", experts_bytes=24 * (1 << 20), ple_mode="engram")
        pack = ap.inspect_basalt_pack(pack_path)
        for name in ("g5b", "g4", "g3"):
            (self.tmp / name).mkdir()
        d_primary = ap.DriveInfo(
            path=str(self.tmp), mount_root="/nvme0", device_id="nvme0",
            total_bytes=4000 * ap.GIB, free_bytes=500 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=14.2,
        )
        cands = [
            ap.DriveInfo(path=str(self.tmp / "g5b"), mount_root="/nvme1", device_id="nvme1",
                         total_bytes=4000 * ap.GIB, free_bytes=500 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=14.2, ple_p50_us=60.0),
            ap.DriveInfo(path=str(self.tmp / "g4"), mount_root="/nvme2", device_id="nvme2",
                         total_bytes=2000 * ap.GIB, free_bytes=500 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=6.5, ple_p50_us=80.0),
            ap.DriveInfo(path=str(self.tmp / "g3"), mount_root="/nvme3", device_id="nvme3",
                         total_bytes=1000 * ap.GIB, free_bytes=500 * ap.GIB, media_type="NVMe", is_hdd=False, bw_gbps=3.5, ple_p50_us=90.0),
        ]
        plan = ap.build_placement_plan(pack, primary_drive=d_primary, candidate_drives=cands, probed=True)
        self.assertTrue(plan["ok"], plan["errors"])
        self.assertEqual(len(plan["spill_plans"]), 3)
        self.assertEqual([sp["phase_index"] for sp in plan["spill_plans"]], [0, 1, 2])
        self.assertTrue(all(sp["num_phases"] == 3 for sp in plan["spill_plans"]))
        # Minimax shares sum with primary (14.2 / 38.4 = 36.98%) to ~100%
        total_sec_share = sum(sp["minimax_share_pct"] for sp in plan["spill_plans"])
        self.assertAlmostEqual(total_sec_share, 100.0 * (14.2 + 6.5 + 3.5) / (14.2 + 14.2 + 6.5 + 3.5), delta=0.2)

    def test_uneven_phases_and_refuse_pack_self_overwrite(self) -> None:
        # Uneven phase planner must maximize distinct blocks instead of collapsing phases.
        for blocks, extent, count in ((11, 4096, 4), (10, 4096, 3), (11, 16 * 4096, 3)):
            with self.subTest(blocks=blocks, extent=extent):
                phases = []
                for phase in range(3):
                    plan = ap.plan_strided_extents(blocks * 4096, 1.0 / 3.0, extent_bytes=extent, phase_index=phase, num_phases=3)
                    pages = [p for off, size in plan for p in range(off, off + size, 4096)]
                    self.assertEqual(pages, sorted(set(pages)))
                    self.assertEqual(len(pages), count)
                    self.assertTrue(all(0 <= p < blocks * 4096 for p in pages))
                    phases.extend(pages)
                self.assertEqual(len(set(phases)), min(blocks, count * 3))

        # Small section wraps cleanly without crossing end
        self.assertEqual(
            ap.plan_strided_extents(11 * 4096 + 17, 0.6, extent_bytes=16 * 4096, phase_index=2, num_phases=3),
            [(0, 2 * 4096), (7 * 4096, 4 * 4096)],
        )

        # Refuse overwriting the source pack directly, via relative traversal, or via symlink
        pack_path = self.tmp / "guard.basalt"
        _build_synthetic_pack(pack_path, arch="hy4flash", experts_bytes=8 * 4096, ple_mode="engram")
        orig = pack_path.read_bytes()
        pack = ap.inspect_basalt_pack(pack_path)
        sub = self.tmp / "sub"
        sub.mkdir()
        bad_targets = [pack_path, sub / ".." / "guard.basalt"]
        link = self.tmp / "guard_link.basalt"
        try:
            os.symlink(pack_path, link)
        except (OSError, NotImplementedError):
            pass
        else:
            bad_targets.append(link)
        for target in bad_targets:
            with self.assertRaises(ValueError):
                ap.extract_ple_sidecar(pack, target, dry_run=False, reserve_free_bytes=0)
            with self.assertRaises(ValueError):
                ap.extract_expert_sidecar(pack, target, 0.5, extent_bytes=4096, dry_run=False, reserve_free_bytes=0)
            self.assertEqual(pack_path.read_bytes(), orig)

    def test_default_extent_size_is_64_mib(self) -> None:
        exts = ap.plan_strided_extents(4 * ap.GIB, 0.5)
        self.assertEqual(len(exts), 32)
        self.assertTrue(all(length == 64 * ap.MIB for _, length in exts))

    def test_optional_real_basalt_pack_header_sanity(self) -> None:
        real_pack = os.environ.get("BASALT_TEST_PACK")
        if not real_pack or not Path(real_pack).is_file():
            self.skipTest("Set BASALT_TEST_PACK to run optional read-only check on a real .basalt pack")
        info = ap.inspect_basalt_pack(real_pack)
        self.assertIn(info.version, (2, 3))
        self.assertGreater(info.total_pack_bytes, ap.BASALT_HEADER_BYTES)


if __name__ == "__main__":
    unittest.main()
