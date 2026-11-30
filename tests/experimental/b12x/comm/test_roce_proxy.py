"""Transport configuration must preserve the fabric's DSCP/ECN marking."""

import pytest

from b12x.comm.roce._proxy import _traffic_class


@pytest.mark.parametrize(
    "override,nccl,expected",
    [
        (None, None, 0),
        (None, "106", 106),
        ("194", "106", 194),
        ("0", "106", 0),
        ("0x6a", None, 106),
        ("255", None, 255),
    ],
)
def test_traffic_class_precedence(monkeypatch, override, nccl, expected):
    for name, value in (("B12X_ROCE_TRAFFIC_CLASS", override), ("NCCL_IB_TC", nccl)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert _traffic_class() == expected


@pytest.mark.parametrize("name", ["B12X_ROCE_TRAFFIC_CLASS", "NCCL_IB_TC"])
@pytest.mark.parametrize("value", ["", "-1", "256", "106x", "1.5"])
def test_invalid_traffic_class_rejected(monkeypatch, name, value):
    monkeypatch.delenv("B12X_ROCE_TRAFFIC_CLASS", raising=False)
    monkeypatch.setenv("NCCL_IB_TC", "106")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        _traffic_class()


def test_route_table_matches_native_peer_rail_pair_order():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123
            assert blobs.raw == b"aaaabbbbcccc"
            assert size == 12 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx = 123
    proxy._lib = Native()
    proxy.world_size, proxy.rank = 3, 0
    try:
        proxy.connect(
            [b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1), (2, 3)], [(1, 0), (3, 2)]]
        )
        with pytest.raises(RuntimeError, match="rails"):
            proxy.connect([b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1)], [(1, 0), (3, 2)]])
    finally:
        proxy._ctx = None


def test_ring_route_table_leaves_non_neighbors_unconnected():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123 and size == 16 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx, proxy._lib = 123, Native()
    proxy.world_size, proxy.rank, proxy.ring = 4, 0, True
    blobs = [b"aaaa", b"bbbb", b"cccc", b"dddd"]
    routes = [[], [(0, 1), (2, 3)], [], [(1, 0), (3, 2)]]
    try:
        proxy.connect(blobs, routes)
        routes[2] = [(0, 0), (1, 1)]
        with pytest.raises(RuntimeError, match="non-neighbors"):
            proxy.connect(blobs, routes)
    finally:
        proxy._ctx = None


def test_layout_places_two_shot_area_after_control():
    """The two-shot area follows the control record; without one the region is unchanged."""
    from b12x.comm.roce._proxy import Layout, load

    try:
        load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    plain = Layout(4, 2 << 20)
    assert plain.pipe_bytes == 0 and plain.total_bytes == plain.pipe_send_off
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.ctrl_off == plain.ctrl_off
    assert piped.pipe_send_off >= piped.ctrl_off + 4096
    assert piped.pipe_recv_off == piped.pipe_send_off + (64 << 20)
    assert piped.shard_cap == 16 << 20
    assert piped.pipe_flag_off == piped.pipe_recv_off + 4 * 2 * piped.shard_cap
    flags = 2 * 4 * piped.max_chunks * 2 * piped.flag_stride
    assert piped.total_bytes == piped.pipe_flag_off + flags
    # Uneven shards round up to whole pages.
    assert Layout(3, 2 << 20, 4096 * 5).shard_cap == 8192
    with pytest.raises(ValueError):
        Layout(4, 2 << 20, 1000)


def test_layout_places_variable_length_area_after_two_shot():
    """Two receive rows per rank and slot, then per-slot chunk flags; without one, nothing changes."""
    from b12x.comm.roce._proxy import ABI_VERSION, Layout, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    assert lib.roce_abi_version() == ABI_VERSION == 14
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.varlen_bytes == 0
    assert piped.varlen_recv_off == piped.varlen_flag_off == piped.total_bytes
    varlen = Layout(4, 2 << 20, 64 << 20, 8 << 20)
    assert varlen.pipe_flag_off == piped.pipe_flag_off
    assert varlen.varlen_recv_off == piped.total_bytes
    assert varlen.varlen_flag_off == varlen.varlen_recv_off + 2 * 4 * (8 << 20)
    flags = 2 * 4 * varlen.varlen_max_chunks * 2 * varlen.flag_stride
    assert varlen.total_bytes == varlen.varlen_flag_off + flags
    # Without a two-shot area the variable-length one follows the control record.
    alone = Layout(2, 4096, 0, 4096)
    assert alone.varlen_recv_off == alone.pipe_send_off == alone.ctrl_off + 4096
    for bad in (1000, (1 << 32) + 4096):
        with pytest.raises(ValueError):
            Layout(4, 2 << 20, 0, bad)


def test_ring_bidir_opcodes_credits_bounds_and_fault_guards(tmp_path):
    """Real C proxy checks: ABI 14 lockstep, opcodes 5..9, credits, half_cap, and guards."""
    import shutil
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _ring_scatter_gather_cute as rsg
    from b12x.comm.roce._proxy import ABI_VERSION

    assert ABI_VERSION == 14
    assert rsg.KIND_RING_RS == 7
    assert rsg.KIND_RING_AG == 8
    assert rsg.KIND_RING_RSAG == 9

    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("RoCE proxy C checks require a C compiler")
    proxy_src = Path(rsg.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ring_bidir.c"
    binary = tmp_path / "check_ring_bidir"
    harness.write_text(
        r"""
#include ROCE_PROXY_SOURCE
#include <assert.h>

static void check_unknown_kind(uint32_t kind) {
  uint32_t control[ROCE_CTRL_BYTES / sizeof(uint32_t)] = {0};
  roce_ctx_t ctx = {0};
  ctx.world = 4;
  ctx.rank = 0;
  ctx.region = (uint8_t*)control;
  ctx.last_seq = 0;
  control[CTRL_SEQ] = 1;
  control[CTRL_SLOT_KIND + 1] = kind;
  atomic_init(&ctx.running, 1);
  atomic_init(&ctx.failed, 0);
  proxy_main(&ctx);
  assert(roce_failed(&ctx));
  assert(strstr(roce_error(&ctx), "unknown op kind") != NULL);
}

int main(void) {
  assert(ROCE_ABI_VERSION == 14);
  assert(RING_WINDOW == 8);
  assert(KIND_ONESHOT == 0);
  assert(KIND_TWOSHOT == 1);
  assert(KIND_VARLEN == 2);
  assert(KIND_REDUCE_SCATTER == 3);
  assert(KIND_GATHER_SHARDS == 4);
  assert(KIND_RING_RS == 7);
  assert(KIND_RING_AG == 8);
  assert(KIND_RING_RSAG == 9);

  assert(KIND_RING2_STEP1 == 5u);
  assert(KIND_RING2_STEP2 == 6u);
  // Unknown opcodes above KIND_RING_RSAG must fail loudly.
  check_unknown_kind(10u);

  // Same-family and cross-family credit_phases checks.
  assert(credit_phases(KIND_ONESHOT, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_ONESHOT, KIND_RING_AG) == 0u);
  assert(credit_phases(KIND_RING2_STEP1, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING2_STEP2, KIND_RING_AG) == 0u);
  assert(credit_phases(KIND_RING_RS, KIND_RING_RS) == CREDIT_RS);
  assert(credit_phases(KIND_RING_RS, KIND_RING_RSAG) == CREDIT_RS);
  assert(credit_phases(KIND_RING_RS, KIND_RING_AG) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_AG, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_REDUCE_SCATTER, KIND_RING_RS) == CREDIT_RS);
  assert(credit_phases(KIND_REDUCE_SCATTER, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_TWOSHOT, KIND_RING_RSAG) == CREDIT_RS);
  assert(credit_phases(KIND_RING_RS, KIND_REDUCE_SCATTER) == CREDIT_RS);
  assert(credit_phases(KIND_RING_AG, KIND_GATHER_SHARDS) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_TWOSHOT) == CREDIT_RS);

  // ring_dir_shard_bounds contiguous coverage across closed-ring world sizes.
  int worlds[] = {3, 4, 5, 8};
  for (int wi = 0; wi < 4; wi++) {
    roce_ctx_t ctx = {0};
    ctx.world = worlds[wi];
    uint32_t total = (uint32_t)(2 * ctx.world * 17);
    for (int dir = 0; dir < 2; dir++) {
      uint32_t expect = dir == 0 ? 0u : total / 2u;
      for (int sh = 0; sh < ctx.world; sh++) {
        uint32_t first = 0, end = 0;
        ring_dir_shard_bounds(&ctx, dir, sh, total, &first, &end);
        assert(first == expect);
        assert(end > first);
        expect = end;
      }
      assert(expect == (dir == 0 ? total / 2u : total));
    }
  }

  // run_ring_bidir_op fault guards fail cleanly before any NIC post.
  uint32_t control[ROCE_CTRL_BYTES / sizeof(uint32_t)] = {0};
  uint8_t dummy_ring = 1;
  roce_ctx_t ctx = {0};
  ctx.region = (uint8_t*)control;
  ctx.world = 4;
  ctx.rank = 0;
  ctx.pipe_bytes = 64u << 20;
  ctx.shard_cap = 16u << 20;

  // ring == NULL rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);

  // ring_open rejected.
  ctx.ring = &dummy_ring;
  ctx.ring_open = 1;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  ctx.ring_open = 0;

  // world < 3 rejected.
  ctx.world = 2;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  ctx.world = 4;

  // (W - 1) * chunks > ROCE_MAX_CHUNKS rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 22, PIPE_PHASE_RS, 0) == -1);

  // Insufficient chunk coverage rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 4, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);

  // Half-shard capacity overflow rejected before entering polling loop.
  ctx.shard_cap = 256;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "half_cap") != NULL);
  ctx.shard_cap = 16u << 20;

  // Zero phases rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, 0, 0) == -1);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"
