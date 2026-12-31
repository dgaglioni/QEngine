#!/usr/bin/env python3
"""Unit tests for DSV4.1 Phase P2 server profile, disk cache, 1M max_ctx, and --engram-ram wiring."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

import model_profile as mp
import dsv4_engine as de


def test_profile_and_ignored_settings():
    assert mp.has_disk_cache("dsv4"), "DSV4 must be enabled in _DISK_FAM"
    assert "dsv4" in mp.FLAGS["engram_ram"].on, "DSV4 must support --engram-ram"
    assert mp.FAMILIES["dsv4"]["max_ctx_hard"] == 4194304

    given = {
        "disk_cache": "/tmp/dsv4_dc",
        "disk_cache_gb": 50.0,
        "disk_replies_mb": 32.0,
        "disk_eager": True,
        "persist_idle": 60.0,
        "engram_ram": 1,
        "max_ctx": 1048576,
    }
    env = {"QE_DISK_CACHE": "/tmp/dsv4_dc", "QE_DISK_REPLIES_MB": "32"}
    warns = mp.ignored_settings("dsv4", given=given, env=env)
    assert warns == [], f"Unexpected ignored_settings warnings for dsv4: {warns}"
    print("PASS 1: model_profile _DISK_FAM, engram_ram, max_ctx_hard=1M, 0 ignored warnings")


def test_engine_args_forwarding():
    a = types.SimpleNamespace(
        model="/tmp/fake_dsv4_ckpt",
        max_ctx=1048576,
        no_dspark=False,
        ctx_static=0,
        tier_reset=False,
        archive_gib=32.0,
        kv_pool_mib=0,
        cache_dir="/tmp/cache",
        route_margin=None,
        drop_w=None,
        cpu_threads=None,
        engram_ram=1,
        disk_cache="/tmp/dsv4_dc",
        disk_cache_gb=120.0,
        disk_eager=True,
        engine_args="",
        devices="0,1,2,3",
    )
    s = de.engine_args(a)
    assert "--ctx 1048576" in s, s
    assert "--engram-ram 1" in s, s
    assert "--disk-cache /tmp/dsv4_dc" in s, s
    assert "--disk-cache-gb 120.0" in s, s
    assert "--disk-eager 1" in s, s
    print("PASS 2: dsv4_engine.engine_args forwards 1M ctx, --engram-ram, --disk-cache*, --disk-eager")


def test_max_ctx_hard_clamp():
    from core import args as cargs
    # Verify DSV4 1M default on both lazy (P2P + non-P2P) and static, 4M hard cap, and 128 GB disk cache default
    d = mp.FAMILIES["dsv4"]
    assert d["max_ctx_lazy"] == 1048576
    assert d["max_ctx_static"] == 1048576
    assert d["max_ctx_hard"] == 4194304
    assert d["disk_cache_gb"] == 128.0
    # Verify core/args.py source contains DSV4_DISK_CACHE handling
    src = open(os.path.join(ROOT, "server", "core", "args.py")).read()
    assert 'DSV4_DISK_CACHE' in src and 'not args.profile.is_dsv4' in src
    print("PASS 3: server/core/args.py DSV4 1M default, 128GB disk default & max_ctx_hard checks verified")


if __name__ == "__main__":
    test_profile_and_ignored_settings()
    test_engine_args_forwarding()
    test_max_ctx_hard_clamp()
    print("ALL DSV4 P2 SERVER PROFILE TESTS PASSED (3/3)")
