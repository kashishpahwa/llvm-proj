#include <stdio.h>
#include <stdlib.h>

#define M 1600
#define N 1600

static double A[N][M];
static double s[M];
static double q[N];
static double p[M];
static double r[N];

__attribute__((noinline))
static void kernel_bicg(int m, int n) {
    for (int i = 0; i < m; i++) {
        s[i] = 0.0;
    }
    for (int i = 0; i < n; i++) {
        q[i] = 0.0;
        for (int j = 0; j < m; j++) {
            s[j] += r[i] * A[i][j];
            q[i] += A[i][j] * p[j];
        }
    }
}

int main(void) {
    for (int i = 0; i < M; i++) p[i] = (double)(i % 16) * 0.0625;
    for (int i = 0; i < N; i++) {
        r[i] = (double)((i + 5) % 16) * 0.0625;
        for (int j = 0; j < M; j++) {
            A[i][j] = (double)((i * (j + 1)) % 16) * 0.0625;
        }
    }

    for (int rep = 0; rep < 60; rep++) {
        kernel_bicg(M, N);
        p[rep % M] += 0.005;
    }

    double checksum = 0.0;
    for (int i = 0; i < M; i++) checksum += s[i];
    for (int i = 0; i < N; i++) checksum += q[i];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
