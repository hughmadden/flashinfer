// Deterministic CPU test harness for RoCEnante ring_service packet ordering.
// Adapted from local-inference-lab/flashinfer#107 (5e5141f5e) for ABI 15
// (RING_WINDOW=16, 64-bit inline flags, ROCE_RELAY_OPS, ring_relays_origin).
// Exercises the production ring_service and ring_service_slot implementation
// without RDMA hardware by intercepting ibv_post_send through a mock ibv_context
// and injecting mailbox arrivals on exact atomic serial loads.
#define _GNU_SOURCE
#include <errno.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint32_t real_atomic_load_u32(const uint32_t* p, int mo) {
  return __atomic_load_n(p, mo);
}
static inline uint32_t real_atomic_load_vu32(const volatile uint32_t* p, int mo) {
  return __atomic_load_n(p, mo);
}
static inline uint64_t real_atomic_load_u64(const uint64_t* p, int mo) {
  return __atomic_load_n(p, mo);
}
static inline uint64_t real_atomic_load_vu64(const volatile uint64_t* p, int mo) {
  return __atomic_load_n(p, mo);
}

static void (*g_on_u64_load)(const uint64_t* ptr) = NULL;
static uint64_t g_u64_loads = 0;

static inline uint64_t hooked_atomic_load_u64(const uint64_t* p, int mo) {
  uint64_t val = real_atomic_load_u64(p, mo);
  g_u64_loads++;
  if (g_on_u64_load != NULL) g_on_u64_load(p);
  return val;
}

#define __atomic_load_n(ptr, mo)                  \
  _Generic((ptr),                                 \
      uint64_t*: hooked_atomic_load_u64,          \
      const uint64_t*: hooked_atomic_load_u64,    \
      volatile uint64_t*: real_atomic_load_vu64,  \
      const volatile uint64_t*: real_atomic_load_vu64, \
      uint32_t*: real_atomic_load_u32,            \
      const uint32_t*: real_atomic_load_u32,      \
      volatile uint32_t*: real_atomic_load_vu32,  \
      const volatile uint32_t*: real_atomic_load_vu32)((ptr), (mo))

#include ROCE_PROXY_SOURCE

#undef __atomic_load_n

#define MAX_EVENTS 64

typedef struct {
  int is_ring_submit;
  int next_rank;
  uint64_t serial;
  uint64_t remote_addr;
  uint32_t nbytes;
  int has_flag;
  uint64_t flag_remote_addr;
  uint64_t flag_value;
} posted_event_t;

typedef struct {
  int previous_rank;
  uint64_t remote_addr;
  uint64_t serial;
} ack_event_t;

static roce_ctx_t* g_active_ctx = NULL;
static posted_event_t g_posted[MAX_EVENTS];
static int g_posted_count = 0;
static ack_event_t g_acks[MAX_EVENTS];
static int g_ack_count = 0;

static void reset_events(void) {
  memset(g_posted, 0, sizeof(g_posted));
  g_posted_count = 0;
  memset(g_acks, 0, sizeof(g_acks));
  g_ack_count = 0;
  g_u64_loads = 0;
  g_on_u64_load = NULL;
}

static int fake_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) {
  (void)qp;
  (void)bad;
  if (wr == NULL) return EINVAL;

  if ((wr->wr_id & RING_COMPLETION) != 0) {
    // Final-hop forward directly into target's collective region (payload + optional 64-bit flag).
    if (g_posted_count >= MAX_EVENTS) return ENOMEM;
    posted_event_t* ev = &g_posted[g_posted_count++];
    memset(ev, 0, sizeof(*ev));
    int origin = (int)((wr->wr_id >> 16) & 0xffu);
    int slot = (int)((wr->wr_id >> 8) & 0xffu);
    int rail = (int)(wr->wr_id & 0xffu);
    ev->is_ring_submit = 0;
    ev->next_rank = (int)g_active_ctx->ring_target[origin][rail][slot];
    ev->serial = g_active_ctx->ring_inflight[origin][rail][slot];
    if (wr->next != NULL) {
      ev->remote_addr = wr->wr.rdma.remote_addr;
      ev->nbytes = wr->sg_list[0].length;
      ev->has_flag = 1;
      ev->flag_remote_addr = wr->next->wr.rdma.remote_addr;
      ev->flag_value = *(const uint64_t*)(uintptr_t)wr->next->sg_list[0].addr;
    } else if (wr->sg_list[0].length == 8 && (wr->send_flags & IBV_SEND_INLINE)) {
      ev->has_flag = 1;
      ev->flag_remote_addr = wr->wr.rdma.remote_addr;
      ev->flag_value = *(const uint64_t*)(uintptr_t)wr->sg_list[0].addr;
    } else {
      ev->remote_addr = wr->wr.rdma.remote_addr;
      ev->nbytes = wr->sg_list[0].length;
    }
    return 0;
  }

  if (wr->next == NULL && wr->sg_list[0].length == 8 && (wr->send_flags & IBV_SEND_INLINE)) {
    // Upstream ACK posted by ring_complete.
    if (g_ack_count >= MAX_EVENTS) return ENOMEM;
    ack_event_t* ack = &g_acks[g_ack_count++];
    ack->previous_rank = (int)wr->wr_id;
    ack->remote_addr = wr->wr.rdma.remote_addr;
    ack->serial = *(const uint64_t*)(uintptr_t)wr->sg_list[0].addr;
    return 0;
  }

  // Intermediate-hop mailbox write posted by ring_submit (optional data -> header -> bell).
  if (g_posted_count >= MAX_EVENTS) return ENOMEM;
  posted_event_t* ev = &g_posted[g_posted_count++];
  memset(ev, 0, sizeof(*ev));
  ev->is_ring_submit = 1;
  ev->next_rank = (int)wr->wr_id;
  struct ibv_send_wr* cur = wr;
  if (cur->next != NULL && cur->next->next != NULL) {
    ev->nbytes = cur->sg_list[0].length;
    cur = cur->next;
  }
  // cur is header, cur->next is bell.
  struct ibv_send_wr* bell = cur->next;
  if (bell == NULL || bell->sg_list[0].length != 8) return EINVAL;
  ev->remote_addr = bell->wr.rdma.remote_addr;
  ev->serial = *(const uint64_t*)(uintptr_t)bell->sg_list[0].addr;
  return 0;
}

typedef struct {
  roce_ctx_t ctx;
  struct ibv_context fake_ibv_ctx;
  struct ibv_qp fake_qps[ROCE_MAX_PEERS];
  struct ibv_mr fake_ring_mr;
  uint8_t* ring_buf;
} test_env_t;

static void init_env(test_env_t* env, int world, int rank, int ring_open) {
  memset(env, 0, sizeof(*env));
  env->ring_buf = (uint8_t*)calloc(1, ring_bytes(world));
  if (env->ring_buf == NULL) abort();

  env->fake_ibv_ctx.ops.post_send = fake_post_send;
  env->fake_ring_mr.lkey = 0x1234u;

  roce_ctx_t* c = &env->ctx;
  c->world = world;
  c->rank = rank;
  c->n_hca = 1;
  c->n_rail = 1;
  c->n_lane = 1;
  c->region_bytes = 1u << 20;
  c->ring = env->ring_buf;
  c->ring_open = ring_open;
  c->ring_mr[0] = &env->fake_ring_mr;

  for (int p = 0; p < world; p++) {
    env->fake_qps[p].context = &env->fake_ibv_ctx;
    c->hca[0].qp[p][0] = &env->fake_qps[p];
    c->rail_hca[p][0] = 0;
    c->peer_addr[p] = (uint64_t)(p + 1) << 32;
    c->peer_rkey[0][p] = 0x2000u + (uint32_t)p;
    c->ring_addr[p] = (uint64_t)(p + 1) << 40;
    c->ring_rkey[0][p] = 0x3000u + (uint32_t)p;
  }
  for (int origin = 0; origin < c->world; origin++) {
    if (origin == c->rank) continue;
    for (int target = 0; target < c->world; target++) {
      if (target == origin || target == c->rank) continue;
      int cur = origin;
      for (int hop = 0; hop < c->world && cur != target; hop++) {
        cur = ring_next_from(c, cur, target);
        if (cur == c->rank) {
          c->ring_relays_origin[origin] = 1;
          break;
        }
      }
    }
  }
  g_active_ctx = c;
  reset_events();
}

static void free_env(test_env_t* env) {
  free(env->ring_buf);
  env->ring_buf = NULL;
  g_active_ctx = NULL;
}

static void publish_packet(roce_ctx_t* c, int origin, int rail, uint64_t serial, int previous,
                           int target, uint64_t offset, uint64_t nbytes, uint64_t flag_offset,
                           uint64_t flag_value) {
  int slot = (int)((serial - 1) % RING_WINDOW);
  ring_mailbox_t* box = ring_inbox(c, origin, rail, slot);
  box->descriptor.target = (uint64_t)target;
  box->descriptor.previous = (uint64_t)previous;
  box->descriptor.offset = offset;
  box->descriptor.nbytes = nbytes;
  box->descriptor.flag_offset = flag_offset;
  box->descriptor.flag_value = flag_value;
  __atomic_store_n(&box->descriptor.serial, serial, __ATOMIC_RELEASE);
}

// Scenario 1: inter-slot arrival during Pass 1 (exact race from flashinfer#107 / core#325).
// Slot 1 (serial=W+2, payload) and slot 3 (serial=W+4, stripe flag) land in posting order
// right after ring_service reads retired serial=2 from slot 1 and before it reads slot 3.
static test_env_t* g_s1_env = NULL;
static const uint64_t* g_s1_trigger_addr = NULL;
static int g_s1_fired = 0;

static void s1_hook(const uint64_t* ptr) {
  if (!g_s1_fired && ptr == g_s1_trigger_addr) {
    g_s1_fired = 1;
    publish_packet(&g_s1_env->ctx, 0, 0, RING_WINDOW + 2, 0, 2, 0x1000, RING_CHUNK_BYTES,
                   UINT64_MAX, 0);
    publish_packet(&g_s1_env->ctx, 0, 0, RING_WINDOW + 4, 0, 2, 0x11000, RING_CHUNK_BYTES,
                   0x40000, 7);
  }
}

static int test_interleaved_pass1(void) {
  test_env_t env;
  init_env(&env, 4, 1, 1);
  for (int s = 0; s < RING_WINDOW; s++) {
    uint64_t retired = (uint64_t)(s + 1);
    env.ctx.ring_seen[0][0][s] = retired;
    ring_inbox(&env.ctx, 0, 0, s)->descriptor.serial = retired;
  }

  g_s1_env = &env;
  g_s1_trigger_addr = &ring_inbox(&env.ctx, 0, 0, 1)->descriptor.serial;
  g_s1_fired = 0;
  g_on_u64_load = s1_hook;

  int rc = ring_service(&env.ctx);
  g_on_u64_load = NULL;
  if (rc != 0) {
    fprintf(stderr, "FAIL interleaved_pass1: ring_service returned %d (%s)\n", rc, env.ctx.err);
    free_env(&env);
    return 1;
  }
  if (!g_s1_fired) {
    fprintf(stderr, "FAIL interleaved_pass1: arrival hook never fired\n");
    free_env(&env);
    return 1;
  }
  if (g_posted_count != 2 || g_posted[0].serial != RING_WINDOW + 2 || g_posted[0].has_flag != 0 ||
      g_posted[1].serial != RING_WINDOW + 4 || g_posted[1].has_flag != 1 ||
      g_posted[1].flag_value != 7) {
    fprintf(stderr,
            "FAIL interleaved_pass1: expected [serial=%u(payload), serial=%u(flag=7)], got count=%d"
            " first=(serial=%llu,has_flag=%d)\n",
            RING_WINDOW + 2, RING_WINDOW + 4, g_posted_count,
            g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull,
            g_posted_count > 0 ? g_posted[0].has_flag : -1);
    free_env(&env);
    return 1;
  }
  free_env(&env);
  printf("PASS interleaved_pass1\n");
  return 0;
}

// Scenario 2: window wraparound (slot W-1 -> slot 0) plus late arrival during Pass 2.
// Serials 2W (slot W-1, payload) and 2W+1 (slot 0, flag) are already present, setting bound=2W+1.
// Right after Pass 2 reads slot 1, serials 2W+2 (slot 1, payload) and 2W+3 (slot 2, flag) land.
// Call 1 must forward only [2W, 2W+1] (leaving >bound to the next call); Call 2 forwards [2W+2, 2W+3].
static test_env_t* g_s2_env = NULL;
static const uint64_t* g_s2_trigger_addr = NULL;
static int g_s2_slot1_loads = 0;

static void s2_hook(const uint64_t* ptr) {
  if (ptr == g_s2_trigger_addr) {
    g_s2_slot1_loads++;
    if (g_s2_slot1_loads == 2) {
      publish_packet(&g_s2_env->ctx, 0, 0, 2 * RING_WINDOW + 2, 0, 2, 0x2000, RING_CHUNK_BYTES,
                     UINT64_MAX, 0);
      publish_packet(&g_s2_env->ctx, 0, 0, 2 * RING_WINDOW + 3, 0, 2, 0x12000, RING_CHUNK_BYTES,
                     0x40080, 10);
    }
  }
}

static int test_pass2_bound_wrap(void) {
  test_env_t env;
  init_env(&env, 4, 1, 0);  // closed ring
  for (int s = 0; s < RING_WINDOW - 1; s++) {
    uint64_t retired = (uint64_t)(RING_WINDOW + 1 + s);
    env.ctx.ring_seen[0][0][s] = retired;
    ring_inbox(&env.ctx, 0, 0, s)->descriptor.serial = retired;
  }
  env.ctx.ring_seen[0][0][RING_WINDOW - 1] = RING_WINDOW;
  ring_inbox(&env.ctx, 0, 0, RING_WINDOW - 1)->descriptor.serial = RING_WINDOW;

  // Pre-land serial 2W (slot W-1) and serial 2W+1 (slot 0, with flag).
  publish_packet(&env.ctx, 0, 0, 2 * RING_WINDOW, 0, 2, 0x1000, RING_CHUNK_BYTES, UINT64_MAX, 0);
  publish_packet(&env.ctx, 0, 0, 2 * RING_WINDOW + 1, 0, 2, 0x11000, RING_CHUNK_BYTES, 0x40000, 9);

  g_s2_env = &env;
  g_s2_trigger_addr = &ring_inbox(&env.ctx, 0, 0, 1)->descriptor.serial;
  g_s2_slot1_loads = 0;
  g_on_u64_load = s2_hook;

  int rc = ring_service(&env.ctx);
  g_on_u64_load = NULL;
  if (rc != 0 || g_s2_slot1_loads != 2 || g_posted_count != 2 ||
      g_posted[0].serial != 2 * RING_WINDOW || g_posted[0].has_flag != 0 ||
      g_posted[1].serial != 2 * RING_WINDOW + 1 || g_posted[1].has_flag != 1) {
    fprintf(stderr, "FAIL pass2_bound_wrap call 1: rc=%d loads=%d count=%d serials=[%llu,%llu]\n",
            rc, g_s2_slot1_loads, g_posted_count,
            g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull,
            g_posted_count > 1 ? (unsigned long long)g_posted[1].serial : 0ull);
    free_env(&env);
    return 1;
  }

  // Call 2 must pick up the held-back [2W+2, 2W+3] in ascending serial order.
  g_posted_count = 0;
  rc = ring_service(&env.ctx);
  if (rc != 0 || g_posted_count != 2 || g_posted[0].serial != 2 * RING_WINDOW + 2 ||
      g_posted[0].has_flag != 0 || g_posted[1].serial != 2 * RING_WINDOW + 3 ||
      g_posted[1].has_flag != 1 || g_posted[1].flag_value != 10) {
    fprintf(stderr, "FAIL pass2_bound_wrap call 2: rc=%d count=%d serials=[%llu,%llu]\n", rc,
            g_posted_count, g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull,
            g_posted_count > 1 ? (unsigned long long)g_posted[1].serial : 0ull);
    free_env(&env);
    return 1;
  }
  free_env(&env);
  printf("PASS pass2_bound_wrap\n");
  return 0;
}

// Scenario 3: intermediate hop (rank 0 -> 1 -> 2 -> 3 on an open chain) with an in-flight
// pending==2 slot completing in Pass 1 alongside an interleaved Pass-1 arrival on slots 1 and 3.
static test_env_t* g_s3_env = NULL;
static const uint64_t* g_s3_trigger_addr = NULL;
static int g_s3_fired = 0;

static void s3_hook(const uint64_t* ptr) {
  if (!g_s3_fired && ptr == g_s3_trigger_addr) {
    g_s3_fired = 1;
    publish_packet(&g_s3_env->ctx, 0, 0, RING_WINDOW + 2, 0, 3, 0x1000, RING_CHUNK_BYTES,
                   UINT64_MAX, 0);
    publish_packet(&g_s3_env->ctx, 0, 0, RING_WINDOW + 4, 0, 3, 0x11000, RING_CHUNK_BYTES,
                   0x40000, 11);
  }
}

static int test_intermediate_hop(void) {
  test_env_t env;
  init_env(&env, 4, 1, 1);
  for (int s = 0; s < RING_WINDOW; s++) {
    uint64_t retired = (uint64_t)(s + 1);
    env.ctx.ring_seen[0][0][s] = retired;
    ring_inbox(&env.ctx, 0, 0, s)->descriptor.serial = retired;
  }

  // Slot 0 holds pending intermediate packet serial=W+1 whose downstream ack already arrived.
  publish_packet(&env.ctx, 0, 0, RING_WINDOW + 1, 0, 3, 0x0, RING_CHUNK_BYTES, UINT64_MAX, 0);
  env.ctx.ring_pending[0][0][0] = 2;
  env.ctx.ring_previous[0][0][0] = 0;
  env.ctx.ring_target[0][0][0] = 3;
  env.ctx.ring_inflight[0][0][0] = RING_WINDOW + 1;
  *ring_ack(&env.ctx, 0, 0, 0) = RING_WINDOW + 1;

  g_s3_env = &env;
  g_s3_trigger_addr = &ring_inbox(&env.ctx, 0, 0, 1)->descriptor.serial;
  g_s3_fired = 0;
  g_on_u64_load = s3_hook;

  int rc = ring_service(&env.ctx);
  g_on_u64_load = NULL;
  if (rc != 0 || !g_s3_fired || g_ack_count != 1 || g_acks[0].serial != RING_WINDOW + 1 ||
      g_acks[0].previous_rank != 0 || env.ctx.ring_pending[0][0][0] != 0 ||
      env.ctx.ring_seen[0][0][0] != RING_WINDOW + 1 || g_posted_count != 2 ||
      !g_posted[0].is_ring_submit || g_posted[0].next_rank != 2 ||
      g_posted[0].serial != RING_WINDOW + 2 || !g_posted[1].is_ring_submit ||
      g_posted[1].next_rank != 2 || g_posted[1].serial != RING_WINDOW + 4) {
    fprintf(stderr,
            "FAIL intermediate_hop: rc=%d acks=%d posted=%d serials=[%llu,%llu] pending0=%d\n", rc,
            g_ack_count, g_posted_count,
            g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull,
            g_posted_count > 1 ? (unsigned long long)g_posted[1].serial : 0ull,
            env.ctx.ring_pending[0][0][0]);
    free_env(&env);
    return 1;
  }
  free_env(&env);
  printf("PASS intermediate_hop\n");
  return 0;
}

// Scenario 4: idle fast path skips Pass 2 when no slot differs from ring_seen (bound == 0).
static int test_idle_fast_path(void) {
  test_env_t env;
  init_env(&env, 4, 1, 1);
  for (int s = 0; s < RING_WINDOW; s++) {
    uint64_t retired = (uint64_t)(s + 1);
    env.ctx.ring_seen[0][0][s] = retired;
    ring_inbox(&env.ctx, 0, 0, s)->descriptor.serial = retired;
  }
  int rc = ring_service(&env.ctx);
  uint64_t relayed_origins = 0;
  for (int origin = 0; origin < env.ctx.world; origin++) {
    if (origin != env.ctx.rank && env.ctx.ring_relays_origin[origin]) relayed_origins++;
  }
  uint64_t expected_loads = relayed_origins * (uint64_t)env.ctx.n_rail * RING_WINDOW;
  if (rc != 0 || g_posted_count != 0 || g_u64_loads != expected_loads) {
    fprintf(stderr, "FAIL idle_fast_path: rc=%d posted=%d loads=%llu (expected %llu)\n", rc,
            g_posted_count, (unsigned long long)g_u64_loads, (unsigned long long)expected_loads);
    free_env(&env);
    return 1;
  }
  free_env(&env);
  printf("PASS idle_fast_path\n");
  return 0;
}

// Scenario 5: queue capacity limit stops forwarding after payload packet, holding the flag packet.
static int test_queue_capacity(void) {
  test_env_t env;
  init_env(&env, 4, 1, 1);
  for (int s = 0; s < RING_WINDOW; s++) {
    uint64_t retired = (uint64_t)(s + 1);
    env.ctx.ring_seen[0][0][s] = retired;
    ring_inbox(&env.ctx, 0, 0, s)->descriptor.serial = retired;
  }
  publish_packet(&env.ctx, 0, 0, RING_WINDOW + 2, 0, 2, 0x1000, RING_CHUNK_BYTES, UINT64_MAX, 0);
  publish_packet(&env.ctx, 0, 0, RING_WINDOW + 4, 0, 2, 0x11000, RING_CHUNK_BYTES, 0x40000, 15);
  env.ctx.hca[0].outstanding[2][0] = ROCE_RELAY_OPS - 1;

  int rc = ring_service(&env.ctx);
  if (rc != 0 || g_posted_count != 1 || g_posted[0].serial != RING_WINDOW + 2 ||
      g_posted[0].has_flag != 0) {
    fprintf(stderr, "FAIL queue_capacity call 1: rc=%d posted=%d first=%llu\n", rc, g_posted_count,
            g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull);
    free_env(&env);
    return 1;
  }

  g_posted_count = 0;
  env.ctx.hca[0].outstanding[2][0] = 0;
  rc = ring_service(&env.ctx);
  if (rc != 0 || g_posted_count != 1 || g_posted[0].serial != RING_WINDOW + 4 ||
      g_posted[0].has_flag != 1 || g_posted[0].flag_value != 15) {
    fprintf(stderr, "FAIL queue_capacity call 2: rc=%d posted=%d first=%llu\n", rc, g_posted_count,
            g_posted_count > 0 ? (unsigned long long)g_posted[0].serial : 0ull);
    free_env(&env);
    return 1;
  }
  free_env(&env);
  printf("PASS queue_capacity\n");
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <case>\n", argv[0]);
    return 2;
  }
  if (strcmp(argv[1], "interleaved_pass1") == 0) return test_interleaved_pass1();
  if (strcmp(argv[1], "pass2_bound_wrap") == 0) return test_pass2_bound_wrap();
  if (strcmp(argv[1], "intermediate_hop") == 0) return test_intermediate_hop();
  if (strcmp(argv[1], "idle_fast_path") == 0) return test_idle_fast_path();
  if (strcmp(argv[1], "queue_capacity") == 0) return test_queue_capacity();
  fprintf(stderr, "unknown test case: %s\n", argv[1]);
  return 2;
}
