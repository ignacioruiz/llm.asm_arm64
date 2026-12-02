// g5_bwprobe.c — memory-bandwidth probe for the G5 protocol (§5).
// Reads a 2 GB buffer with a 64-byte stride-free sequential sweep and
// reduces, so the compiler cannot elide the loads. Prints GB/s to stdout.
// Usage: bwprobe [threads]   (default 1; the buffer is split evenly between
//   threads that start on a barrier — t=1 gives the per-core read rate a
//   single-threaded decode can hope for, t=nproc the host's total)
// 3 runs recommended; take the median externally
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#define SIZE (2u * 1024u * 1024u * 1024u)   // 2 GB
#define MAXT 256

static unsigned char *base;
static size_t chunk;
static pthread_barrier_t bar;

static void *sweep(void *arg) {
    unsigned char *p = base + (size_t)arg * chunk;
    volatile unsigned long acc = 0;
    pthread_barrier_wait(&bar);                    // start together
    for (size_t i = 0; i < chunk; i += 64)         // one cache line at a time
        acc += p[i];
    pthread_barrier_wait(&bar);                    // done
    (void)acc;
    return NULL;
}

int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 1;
    if (nt < 1 || nt > MAXT) { fprintf(stderr, "threads must be 1..%d\n", MAXT); return 1; }
    unsigned char *buf = malloc(SIZE);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(buf, 1, SIZE);                        // touch + page in
    base = buf;
    chunk = (SIZE / nt) & ~(size_t)63;
    pthread_barrier_init(&bar, NULL, (unsigned)nt + 1);
    pthread_t th[MAXT];
    for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, sweep, (void *)(size_t)i);
    struct timespec t0, t1;
    pthread_barrier_wait(&bar);                    // releases the workers
    clock_gettime(CLOCK_MONOTONIC, &t0);
    pthread_barrier_wait(&bar);                    // all workers done
    clock_gettime(CLOCK_MONOTONIC, &t1);
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("%.2f\n", ((double)chunk * nt / s) / 1e9);
    free(buf);
    return 0;
}
