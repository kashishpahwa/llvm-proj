#include <stdio.h>
#include <stdlib.h>

#define N 1600

static double A[N][N];
static double x1[N];
static double x2[N];
static double y1_arr[N];
static double y2_arr[N];

__attribute__((noinline))
static void kernel_mvt(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            x1[i] += A[i][j] * y1_arr[j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            x2[i] += A[j][i] * y2_arr[j];
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        x1[i] = (double)(i % 8) * 0.125;
        x2[i] = (double)((i + 1) % 8) * 0.125;
        y1_arr[i] = (double)((i + 3) % 16) * 0.0625;
        y2_arr[i] = (double)((i + 7) % 16) * 0.0625;
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)((i * j + i + j) % 16) * 0.03125;
        }
    }

    for (int rep = 0; rep < 60; rep++) {
        kernel_mvt(N);
        y1_arr[rep % N] += 0.001;
    }

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        checksum += x1[i] + x2[i];
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
