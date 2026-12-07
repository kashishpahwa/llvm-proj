#include <stdio.h>
#include <stdlib.h>

#define N 1200

static double A[N][N];
static double x1[N];
static double x2[N];
static double y1_arr[N];
static double y2_arr[N];

__attribute__((noinline))
static void kernel_mvt_row(int n) {
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) sum += A[i][j] * y1_arr[j];
        x1[i] += sum;
    }
    /* Row-major outer-j loop for contiguous A[j][i] access */
    for (int j = 0; j < n; j++) {
        double y2j = y2_arr[j];
        for (int i = 0; i < n; i++) x2[i] += A[j][i] * y2j;
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        x1[i] = (double)(i % 8) * 0.125;
        x2[i] = (double)((i + 1) % 8) * 0.125;
        y1_arr[i] = (double)((i + 3) % 16) * 0.0625;
        y2_arr[i] = (double)((i + 7) % 16) * 0.0625;
        for (int j = 0; j < N; j++) A[i][j] = (double)((i * j + i + j) % 16) * 0.03125;
    }

    for (int rep = 0; rep < 80; rep++) {
        kernel_mvt_row(N);
        y1_arr[rep % N] += 0.001;
    }

    double checksum = 0.0;
    for (int i = 0; i < N; i++) checksum += x1[i] + x2[i];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
