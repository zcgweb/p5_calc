/* 5_v2.c — incremental 2-sum table solver, optimized for high thread counts
 *
 * Baseline 5_new_inc.c structure: per-c parallel region over d with
 * schedule(dynamic,1) → ~1980 regions, ~2M atomic chunk dispatches, plus a
 * serial insert phase between regions that idles all threads.  Both costs
 * grow with thread count and dominate once threads > ~36 on Kunpeng, letting
 * the single-region ori variant pull ahead at 40/48 threads.
 *
 * This file keeps the incremental-table idea (pairs b < c only, small-c
 * locality) but removes the per-c-region overhead.  Selectable via env:
 *
 *   V2MODE=0  per-c region, schedule(dynamic,1)   (exact original behaviour)
 *   V2MODE=1  per-c region, schedule(dynamic,64)  (atomics /30)
 *   V2MODE=2  per-c region, schedule(static,1)    (zero atomics, cyclic)
 *   V2MODE=3  grouped incremental (default 3):
 *               insert V2GROUP columns once, then ONE parallel-for over the
 *               group's c values (d loop serial inside, exactly like ori).
 *               regions ≈ n/G (31 for G=64), dispatches ≈ n total (1996),
 *               early groups still search a small table.  Requires the same
 *               b>=c reject ori uses, because the table over-inserts by up to
 *               G-1 columns (never triggers a correctness issue).
 *
 * Completeness invariant: every pair with b < c is present exactly when needed
 * (grouped mode is a superset, filtered by b>=c reject).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

typedef uint64_t u64;
typedef uint32_t u32;
typedef __uint128_t u128;

#define HASH_MUL  0x9E3779B97F4A7C15ULL
#define HASH_MUL2 0xD1B54A32D192ED03ULL
#define SHIFT    16
#define ABMASK   ((1u << SHIFT) - 1)
#define SOL_CAP  (1 << 20)
#define MAX_THREADS 256
#define SOL_INIT  64
#define U64_LIMIT 7131

#ifndef LF_MUL
#define LF_MUL 2
#endif
#ifndef W_MAX
#define W_MAX 30
#endif
#ifndef W_MIN
#define W_MIN 16
#endif
#ifndef W_TARGET_MUL
#define W_TARGET_MUL 8
#endif

typedef struct {
    u32 (*sol)[6];
    int n, cap, overflow;
} SolBuf;

static void solbuf_push(SolBuf *b, const u32 s[6]) {
    if (b->n >= b->cap) {
        int nc = b->cap ? b->cap * 2 : SOL_INIT;
        u32 (*ns)[6] = (u32 (*)[6])realloc(b->sol, sizeof(u32) * 6 * (size_t)nc);
        if (!ns) { b->overflow++; return; }
        b->sol = ns; b->cap = nc;
    }
    memcpy(b->sol[b->n], s, sizeof(u32) * 6);
    b->n++;
}

static int cmp_sol(const void *x, const void *y) {
    const u32 *a = (const u32 *)x, *b = (const u32 *)y;
    for (int i = 0; i < 6; i++)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

static u64 mix128(u128 x) {
    u64 lo = (u64)x, hi = (u64)(x >> 64);
    lo ^= hi * 0x9E3779B97F4A7C15ULL;
    lo *= 0xBF58476D1CE4E5B9ULL;
    lo ^= lo >> 31;
    lo *= 0x94D049BB133111EBULL;
    return lo ^ (lo >> 31);
}

static inline u64 key_id(u64 x) { return x; }

#define DEFINE_SOLVER(SUF, UT, KEYH) \
static int solve##SUF(int n, int begin, int nthreads, const char *tag) { \
    double tt0 = omp_get_wtime(); \
    UT *f5 = (UT *)malloc((size_t)(n + 1) * sizeof(UT)); \
    for (int i = 0; i <= n; i++) { UT x = (UT)i, x2 = x * x; f5[i] = x2 * x2 * x; } \
    u64 npairs = (u64)n * (n - 1) / 2; \
    /* Adaptive LF_MUL: use small table (fits L3) for small datasets, \
     * larger table (lower load) for big datasets where L3 is hopeless */ \
    int lfmul = LF_MUL; \
    int tlog = 1; \
    while (tlog < 31 && (1ULL << tlog) < npairs * (u64)lfmul) tlog++; \
    { size_t tblB = ((size_t)1 << tlog) * 12; \
      if (tblB > 50UL * 1024 * 1024) { lfmul = 4; tlog = 1; \
        while (tlog < 31 && (1ULL << tlog) < npairs * (u64)lfmul) tlog++; } } \
    size_t tsize = (size_t)1 << tlog, tmask = tsize - 1; \
    u64 *ht_key = (u64 *)calloc(tsize, sizeof(u64)); \
    u32 *ht_ab  = (u32 *)malloc(tsize * sizeof(u32)); \
    int w; \
    { const char *wb = getenv("W_BITS"); \
      if (wb && *wb) { w = atoi(wb); if (w < 6) w = 6; if (w > 30) w = 30; } \
      else { u64 want = npairs * W_TARGET_MUL; w = W_MIN; while (w < W_MAX && (1ULL << w) < want) w++; } \
    } \
    u64 bmask = ((u64)1 << w) - 1; \
    u64 *bm  = (u64 *)calloc((size_t)1 << (w - 6), sizeof(u64)); \
    u64 *bm2 = (u64 *)calloc((size_t)1 << (w - 6), sizeof(u64)); \
    int sysmax = omp_get_max_threads(); \
    int thr = nthreads > 0 ? nthreads : sysmax; \
    if (thr > MAX_THREADS) thr = MAX_THREADS; \
    omp_set_num_threads(thr); \
    SolBuf *tb = (SolBuf *)calloc((size_t)thr, sizeof(SolBuf)); \
    const UT minpair = f5[begin] + f5[begin + 1]; \
    const UT f5end = f5[n]; \
    int cstart = begin + 2 > 3 ? begin + 2 : 3; \
    int vmode = 3, vgrp = 64; \
    { const char *v = getenv("V2MODE"); if (v && *v) { vmode = atoi(v); if (vmode < 0) vmode = 0; } \
      const char *g = getenv("V2GROUP"); if (g && *g) { vgrp = atoi(g); if (vgrp < 1) vgrp = 1; } } \
    long long z_iters = 0, nins = 0; \
    double t_ins = 0, t_srch = 0; \
    if (vmode >= 3) { \
        /* grouped incremental: insert the group's columns, then parallel-for over c */ \
        for (int c0 = cstart; c0 <= n - 2; c0 += vgrp) { \
            int c1 = c0 + vgrp - 1; if (c1 > n - 2) c1 = n - 2; \
            double ti0 = omp_get_wtime(); \
            for (int bnew = c0 - 1; bnew <= c1 - 1; bnew++) { \
                if (bnew < begin + 1) continue; \
                UT fb = f5[bnew]; \
                for (int a = begin; a <= bnew - 1; a++) { \
                    UT key = f5[a] + fb; u64 k64 = KEYH(key); \
                    size_t h = (size_t)((k64 * HASH_MUL) >> (64 - tlog)); \
                    while (ht_key[h] && ht_key[h] != k64) h = (h + 1) & tmask; \
                    if (ht_key[h] == 0) { ht_key[h] = k64; ht_ab[h] = ((u32)a << SHIFT) | (u32)bnew; } \
                    bm[(k64 & bmask) >> 6] |= 1ULL << ((k64 & bmask) & 63); \
                    bm2[((k64 * HASH_MUL2) >> (64 - w)) >> 6] |= 1ULL << (((k64 * HASH_MUL2) >> (64 - w)) & 63); \
                    nins++; \
                } \
            } \
            t_ins += omp_get_wtime() - ti0; \
            double ts0 = omp_get_wtime(); \
            _Pragma("omp parallel for schedule(dynamic, 1) if(c1 - c0 + 1 >= 4) reduction(+:z_iters)") \
            for (int c = c0; c <= c1; c++) { \
                int tid = omp_get_thread_num(); SolBuf *myb = &tb[tid]; \
                const UT *f5c = f5; \
                const UT maxpair_c = f5c[c - 2] + f5c[c - 1]; \
                for (int d = c + 1; d <= n - 1; d++) { \
                    UT S3 = f5c[c] + f5c[d]; \
                    if (S3 + minpair > f5end) break; \
                    int zlo = d + 1, zhi = d; \
                    for (int e = d + 1; e <= n; e++) { \
                        UT B = S3 + f5c[e]; \
                        UT lo = B + minpair; \
                        if (lo > f5end) break; \
                        while (zlo <= n && f5c[zlo] < lo) zlo++; \
                        if (zlo > n) break; \
                        UT hi = f5end; \
                        if (B <= ~(UT)0 - maxpair_c) { \
                            UT hp = B + maxpair_c; \
                            if (hp < hi) hi = hp; \
                        } \
                        while (zhi + 1 <= n && f5c[zhi + 1] <= hi) zhi++; \
                        if (zhi <= e) break; \
                        int zs = zlo > e + 1 ? zlo : e + 1; \
                        const UT *zp = f5c + zs; \
                        const UT *zend = f5c + zhi; \
                        z_iters += zhi - zs + 1; \
                        for (; zp <= zend; zp++) { \
                            u64 p64 = KEYH((UT)(*zp - B)); \
                            u64 m1 = p64 & bmask; \
                            if (__builtin_expect(!(bm[m1 >> 6] & (1ULL << (m1 & 63))), 1)) continue; \
                            u64 m2 = (p64 * HASH_MUL2) >> (64 - w); \
                            if (__builtin_expect(!(bm2[m2 >> 6] & (1ULL << (m2 & 63))), 1)) continue; \
                            size_t h = (size_t)((p64 * HASH_MUL) >> (64 - tlog)); \
                            while (ht_key[h] && ht_key[h] != p64) h = (h + 1) & tmask; \
                            if (ht_key[h] != p64) continue; \
                            u32 ab = ht_ab[h]; int a = (int)(ab >> SHIFT), b = (int)(ab & ABMASK); \
                            if (b >= c) continue; \
                            int z = (int)(zp - f5c); \
                            if (f5c[a]+f5c[b]+f5c[c]+f5c[d]+f5c[e] != f5c[z]) continue; \
                            u32 s[6] = { (u32)a, (u32)b, (u32)c, (u32)d, (u32)e, (u32)z }; \
                            solbuf_push(myb, s); \
                        } \
                    } \
                } \
            } \
            t_srch += omp_get_wtime() - ts0; \
        } \
    } else { \
        /* per-c region: insert one column, then parallel region over d */ \
        for (int c = cstart; c <= n - 2; c++) { \
            double ti0 = omp_get_wtime(); \
            { \
                int bnew = c - 1; \
                if (bnew >= begin + 1) { \
                    UT fb = f5[bnew]; \
                    for (int a = begin; a <= bnew - 1; a++) { \
                        UT key = f5[a] + fb; u64 k64 = KEYH(key); \
                        size_t h = (size_t)((k64 * HASH_MUL) >> (64 - tlog)); \
                        while (ht_key[h] && ht_key[h] != k64) h = (h + 1) & tmask; \
                        if (ht_key[h] == 0) { ht_key[h] = k64; ht_ab[h] = ((u32)a << SHIFT) | (u32)bnew; } \
                        bm[(k64 & bmask) >> 6] |= 1ULL << ((k64 & bmask) & 63); \
                        bm2[((k64 * HASH_MUL2) >> (64 - w)) >> 6] |= 1ULL << (((k64 * HASH_MUL2) >> (64 - w)) & 63); \
                        nins++; \
                    } \
                } \
            } \
            t_ins += omp_get_wtime() - ti0; \
            double ts0 = omp_get_wtime(); \
            const UT maxpair_c = f5[c - 2] + f5[c - 1]; \
            const int dlo = c + 1, dhi = n - 1; \
            const int dcount = dhi - dlo + 1; \
            if (dcount <= 0) continue; \
            _Pragma("omp parallel for schedule(dynamic, 1) if(dcount >= 16) reduction(+:z_iters)") \
            for (int di = 0; di < dcount; di++) { \
                int d = dlo + di; \
                int tid = omp_get_thread_num(); SolBuf *myb = &tb[tid]; \
                const UT *f5c = f5; \
                UT S3 = f5c[c] + f5c[d]; \
                if (S3 + minpair > f5end) continue; \
                int zlo = d + 1, zhi = d; \
                for (int e = d + 1; e <= n; e++) { \
                    UT B = S3 + f5c[e]; \
                    UT lo = B + minpair; \
                    if (lo > f5end) break; \
                    while (zlo <= n && f5c[zlo] < lo) zlo++; \
                    if (zlo > n) break; \
                    UT hi = f5end; \
                    if (B <= ~(UT)0 - maxpair_c) { \
                        UT hp = B + maxpair_c; \
                        if (hp < hi) hi = hp; \
                    } \
                    while (zhi + 1 <= n && f5c[zhi + 1] <= hi) zhi++; \
                    if (zhi <= e) break; \
                    int zs = zlo > e + 1 ? zlo : e + 1; \
                    const UT *zp = f5c + zs; \
                    const UT *zend = f5c + zhi; \
                    z_iters += zhi - zs + 1; \
                    for (; zp <= zend; zp++) { \
                        u64 p64 = KEYH((UT)(*zp - B)); \
                        u64 m1 = p64 & bmask; \
                        if (__builtin_expect(!(bm[m1 >> 6] & (1ULL << (m1 & 63))), 1)) continue; \
                        u64 m2 = (p64 * HASH_MUL2) >> (64 - w); \
                        if (__builtin_expect(!(bm2[m2 >> 6] & (1ULL << (m2 & 63))), 1)) continue; \
                        size_t h = (size_t)((p64 * HASH_MUL) >> (64 - tlog)); \
                        while (ht_key[h] && ht_key[h] != p64) h = (h + 1) & tmask; \
                        if (ht_key[h] != p64) continue; \
                        u32 ab = ht_ab[h]; int a = (int)(ab >> SHIFT), b = (int)(ab & ABMASK); \
                        if (b >= c) continue; \
                        int z = (int)(zp - f5c); \
                        if (f5c[a]+f5c[b]+f5c[c]+f5c[d]+f5c[e] != f5c[z]) continue; \
                        u32 s[6] = { (u32)a, (u32)b, (u32)c, (u32)d, (u32)e, (u32)z }; \
                        solbuf_push(myb, s); \
                    } \
                } \
            } \
            t_srch += omp_get_wtime() - ts0; \
        } \
    } \
    double tsearch = t_srch, tbuild = t_ins; \
    u32 (*sols)[6] = (u32 (*)[6])malloc(sizeof(u32) * 6 * (size_t)SOL_CAP); \
    int nsol = 0, dropped = 0; \
    for (int t = 0; t < thr; t++) { \
        dropped += tb[t].overflow; \
        for (int i = 0; i < tb[t].n; i++) { \
            if (nsol < SOL_CAP) memcpy(sols[nsol++], tb[t].sol[i], sizeof(u32) * 6); \
            else dropped++; \
        } \
        free(tb[t].sol); \
    } \
    free(tb); \
    qsort(sols, nsol, sizeof(sols[0]), cmp_sol); \
    printf("Solutions (vars >= %d, z <= %d): %d\n\n", begin, n, nsol); \
    for (int i = 0; i < nsol; i++) { \
        int a=sols[i][0],b=sols[i][1],c=sols[i][2],d=sols[i][3],e=sols[i][4],z=sols[i][5]; \
        printf("  %d^5 + %d^5 + %d^5 + %d^5 + %d^5 = %d^5   [%s]\n", \
               a,b,c,d,e,z, f5[a]+f5[b]+f5[c]+f5[d]+f5[e]==f5[z]?"OK":"FAIL"); \
    } \
    printf("\nTotal: %d | threads %d | inserts %lld\n", nsol, thr, nins); \
    printf("Timing: insert %.4fs | search %.4fs | total %.4fs | 2-sums %llu | z-iters %lld | v2mode %d grp %d lfmul %d\n", \
           tbuild, tsearch, tbuild+tsearch, (unsigned long long)npairs, z_iters, vmode, vgrp, lfmul); \
    free(sols); \
    free(bm2); free(bm); free(ht_key); free(ht_ab); free(f5); \
    return 0; \
}

DEFINE_SOLVER(64, u64, key_id)
DEFINE_SOLVER(128, u128, mix128)

int main(int argc, char **argv) {
    int nthreads = 0, begin = 1, end = 200;
    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] == 'p') { if (i+1<argc) nthreads = atoi(argv[++i]); }
        else if (argv[i][0] == '-' && argv[i][1] == 'b') { if (i+1<argc) begin = atoi(argv[++i]); }
        else if (argv[i][0] == '-' && argv[i][1] == 'e') { if (i+1<argc) end = atoi(argv[++i]); }
    }
    if (end < begin) return 1;
    int use128 = (end > U64_LIMIT) || getenv("FORCE128") != NULL;
    fprintf(stderr, "Range: [%d,%d] thr=%d width=%s\n", begin, end,
            nthreads>0?nthreads:omp_get_max_threads(), use128?"128":"64");
    if (use128) return solve128(end, begin, nthreads, " 128-bit");
    return solve64(end, begin, nthreads, "");
}