#include <stdio.h>
#include <stdlib.h>

#define M 320
#define N 320

static double A[M][M];
static double B[M][N];

__attribute__((noinline))
static void kernel_trmm_col(int m, int n, double alpha) {
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            double acc = B[i][j];
            for (int k = i + 1; k < m; k++) {
                acc += A[k][i] * B[k][j];
            }
            B[i][j] = alpha * acc;
        }
    }
}

int main(void) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) A[i][j] = (i > j) ? (double)((i + j) % 8) * 0.03125 : 0.0;
        A[i][i] = 1.0;
        for (int j = 0; j < N; j++) B[i][j] = (double)((i * j + 3) % 16) * 0.0625;
    }
    for (int rep = 0; rep < 6; rep++) {
        kernel_trmm_col(M, N, 0.75);
    }
    double checksum = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            checksum += B[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
