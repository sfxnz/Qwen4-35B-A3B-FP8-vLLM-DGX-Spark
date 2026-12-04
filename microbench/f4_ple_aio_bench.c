/* F4 (Track B3): Standalone 512B O_DIRECT Linux AIO gather microbenchmark for Qwen4-35B-A3B-FP8
 * 20.48 GB ple_ngram_table (128 shards, 2 orders x 8 heads = 16 heads/tok, 128 B FP8 row/head).
 *
 * Adapted from verified MIT Linux AIO O_DIRECT pattern in
 * sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vllm-2x-spark (commit 98341aa4, engram_native.c).
 * Uses native Linux AIO syscalls (SYS_io_setup / SYS_io_submit / SYS_io_getevents) so it works
 * inside Docker containers where io_uring_setup returns EPERM, with zero page-cache pollution.
 *
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static inline int sys_io_setup(unsigned nr, aio_context_t *ctx) {
    long r = syscall(SYS_io_setup, nr, ctx);
    return r < 0 ? -errno : 0;
}

static inline int sys_io_destroy(aio_context_t ctx) {
    long r = syscall(SYS_io_destroy, ctx);
    return r < 0 ? -errno : 0;
}

static inline int sys_io_submit(aio_context_t ctx, long nr, struct iocb **iocbpp) {
    long r = syscall(SYS_io_submit, ctx, nr, iocbpp);
    return r < 0 ? -errno : (int)r;
}

static inline int sys_io_getevents(aio_context_t ctx, long min_nr, long nr,
                                   struct io_event *events, struct timespec *timeout) {
    long r = syscall(SYS_io_getevents, ctx, min_nr, nr, events, timeout);
    return r < 0 ? -errno : (int)r;
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

/* Probe minimum valid O_DIRECT alignment (512 or 4096 B) for fd. */
int ple_dio_align(int fd) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, 4096) != 0) return 0;
    int align = 0;
    if (pread(fd, p, 512, 0) >= 0) {
        align = 512;
    } else if (pread(fd, p, 4096, 0) >= 0) {
        align = 4096;
    }
    free(p);
    return align;
}

typedef struct {
    aio_context_t ctx;
    uint8_t *buf;
    struct iocb *cbs;
    struct iocb **ptrs;
    struct io_event *evs;
    int *free_slots;
    int qd;
    int slot_bytes;
} ple_aio_t;

void *ple_aio_create(int qd, int slot_bytes) {
    if (qd < 2) qd = 2;
    if (qd > 512) qd = 512;
    if (slot_bytes < 4096) slot_bytes = 4096;
    ple_aio_t *a = (ple_aio_t *)calloc(1, sizeof *a);
    if (!a) return NULL;
    if (sys_io_setup((unsigned)qd, &a->ctx) < 0) {
        free(a);
        return NULL;
    }
    if (posix_memalign((void **)&a->buf, 4096, (size_t)qd * (size_t)slot_bytes) != 0) {
        sys_io_destroy(a->ctx);
        free(a);
        return NULL;
    }
    a->cbs = (struct iocb *)calloc((size_t)qd, sizeof(struct iocb));
    a->ptrs = (struct iocb **)malloc((size_t)qd * sizeof(struct iocb *));
    a->evs = (struct io_event *)malloc((size_t)qd * sizeof(struct io_event));
    a->free_slots = (int *)malloc((size_t)qd * sizeof(int));
    if (!a->cbs || !a->ptrs || !a->evs || !a->free_slots) {
        sys_io_destroy(a->ctx);
        free(a->buf);
        free(a->cbs);
        free(a->ptrs);
        free(a->evs);
        free(a->free_slots);
        free(a);
        return NULL;
    }
    a->qd = qd;
    a->slot_bytes = slot_bytes;
    return a;
}

void ple_aio_destroy(void *ptr) {
    ple_aio_t *a = (ple_aio_t *)ptr;
    if (!a) return;
    if (a->ctx) sys_io_destroy(a->ctx);
    free(a->buf);
    free(a->cbs);
    free(a->ptrs);
    free(a->evs);
    free(a->free_slots);
    free(a);
}

/* Execute n_lookups random O_DIRECT sector reads across n_fds shards.
 * Each lookup reads `row_bytes` (128 B) rounded up to `align` (512 or 4096 B).
 * Copies gathered row bytes into `dst_out` ([n_lookups * row_bytes]) to include CPU copy cost.
 * Returns elapsed time in microseconds, or negative -errno on error.
 */
double ple_aio_gather_bench(
    void *aio_ptr,
    const int *fds,
    const int64_t *fd_sizes,
    int n_fds,
    int align,
    int row_bytes,
    int n_lookups,
    uint64_t seed,
    uint8_t *dst_out,
    int64_t *bytes_read_out
) {
    ple_aio_t *a = (ple_aio_t *)aio_ptr;
    if (!a || !fds || n_fds <= 0 || align <= 0 || (align & (align - 1)) != 0 || n_lookups <= 0)
        return -EINVAL;

    const int qd = a->qd;
    const int slot_bytes = a->slot_bytes;
    const int64_t amask = (int64_t)(align - 1);
    const size_t read_len = (size_t)((row_bytes + align - 1) & ~(align - 1));
    if ((int)read_len > slot_bytes) return -EINVAL;

    int free_top = qd;
    for (int i = 0; i < qd; i++) a->free_slots[i] = qd - 1 - i;

    /* Pre-generate lookup offsets so RNG stays outside timed I/O window. */
    int *req_fd = (int *)malloc((size_t)n_lookups * sizeof(int));
    int64_t *req_off = (int64_t *)malloc((size_t)n_lookups * sizeof(int64_t));
    uint16_t *req_in_off = (uint16_t *)malloc((size_t)n_lookups * sizeof(uint16_t));
    if (!req_fd || !req_off || !req_in_off) {
        free(req_fd);
        free(req_off);
        free(req_in_off);
        return -ENOMEM;
    }

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < n_lookups; i++) {
        int fidx = (int)(xorshift64(&rng) % (uint64_t)n_fds);
        int64_t sz = fd_sizes[fidx];
        int64_t n_rows = (sz - (int64_t)align) / (int64_t)row_bytes;
        if (n_rows < 1) n_rows = 1;
        int64_t row_id = (int64_t)(xorshift64(&rng) % (uint64_t)n_rows);
        int64_t byte_off = row_id * (int64_t)row_bytes;
        int64_t a_off = byte_off & ~amask;
        req_fd[i] = fds[fidx];
        req_off[i] = a_off;
        req_in_off[i] = (uint16_t)(byte_off - a_off);
    }

    int *slot_req = (int *)malloc((size_t)qd * sizeof(int));
    if (!slot_req) {
        free(req_fd);
        free(req_off);
        free(req_in_off);
        return -ENOMEM;
    }

    double t0 = now_us();
    int cur = 0;
    int inflight = 0;
    int pend_off = 0;
    int pend_len = 0;
    int rc = 0;
    int64_t total_read = 0;

    while (cur < n_lookups || pend_off < pend_len || inflight > 0) {
        if (pend_off == pend_len) {
            pend_off = 0;
            pend_len = 0;
            while (free_top > 0 && cur < n_lookups) {
                int sl = a->free_slots[--free_top];
                slot_req[sl] = cur;
                struct iocb *cb = &a->cbs[sl];
                memset(cb, 0, sizeof *cb);
                cb->aio_data = (uint64_t)sl;
                cb->aio_lio_opcode = IOCB_CMD_PREAD;
                cb->aio_fildes = (uint32_t)req_fd[cur];
                cb->aio_buf = (uint64_t)(uintptr_t)(a->buf + (size_t)sl * (size_t)slot_bytes);
                cb->aio_nbytes = (uint64_t)read_len;
                cb->aio_offset = req_off[cur];
                a->ptrs[pend_len++] = cb;
                cur++;
            }
        }

        while (pend_off < pend_len) {
            int r = sys_io_submit(a->ctx, pend_len - pend_off, a->ptrs + pend_off);
            if (r < 0) {
                if (r == -EINTR) continue;
                if (r == -EAGAIN && inflight > 0) break;
                rc = r;
                goto drain;
            }
            pend_off += r;
            inflight += r;
        }

        if (inflight > 0) {
            long min_nr = (cur < n_lookups || pend_off < pend_len)
                              ? (inflight >= qd / 2 ? qd / 4 : 1)
                              : inflight;
            if (min_nr > inflight) min_nr = inflight;
            int got;
            do {
                got = sys_io_getevents(a->ctx, min_nr, inflight, a->evs, NULL);
            } while (got == -EINTR);
            if (got < 0) {
                rc = got;
                goto drain;
            }
            for (int i = 0; i < got; i++) {
                int sl = (int)a->evs[i].data;
                int64_t res = a->evs[i].res;
                int req_i = slot_req[sl];
                if (res < (int64_t)(req_in_off[req_i] + row_bytes)) {
                    rc = res < 0 ? (int)res : -EIO;
                } else {
                    total_read += res;
                    if (dst_out) {
                        memcpy(
                            dst_out + (size_t)req_i * (size_t)row_bytes,
                            a->buf + (size_t)sl * (size_t)slot_bytes + req_in_off[req_i],
                            (size_t)row_bytes
                        );
                    }
                }
                a->free_slots[free_top++] = sl;
                inflight--;
            }
            if (rc) goto drain;
        }
    }

    double elapsed_us = now_us() - t0;
    if (bytes_read_out) *bytes_read_out = total_read;
    free(slot_req);
    free(req_fd);
    free(req_off);
    free(req_in_off);
    return elapsed_us;

drain:
    while (inflight > 0) {
        int got = sys_io_getevents(a->ctx, 1, inflight, a->evs, NULL);
        if (got <= 0) break;
        inflight -= got;
    }
    free(slot_req);
    free(req_fd);
    free(req_off);
    free(req_in_off);
    return (double)rc;
}
