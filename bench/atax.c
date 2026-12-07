#include <stdio.h>
#include <stdlib.h>

#define M 1600
#define N 1600

static double A[M][N];
static double x[N];
static double y[N];
static double tmp[M];

__attribute__((noinline))
static void kernel_atax(int m, int n) {
    for (int i = 0; i < n; i++) {
        y[i] = 0.0;
    }
    for (int i = 0; i < m; i++) {
        tmp[i] = 0.0;
        for (int j = 0; j < n; j++) {
            tmp[i] += A[i][j] * x[j];
        }
        for (int j = 0; j < n; j++) {
            y[j] += A[i][j] * tmp[i];
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        x[i] = 1.0 + ((double)i / (double)N);
    }
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)((i + j) % 16) * 0.0625;
        }
    }

    for (int rep = 0; rep < 60; rep++) {
        kernel_atax(M, N);
        x[rep % N] += 0.001;
    }

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        checksum += y[i];
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
