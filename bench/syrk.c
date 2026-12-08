#include <stdio.h>
#include <stdlib.h>

#define N 320
#define M 320

static double C[N][N];
static double A[N][M];

__attribute__((noinline))
static void kernel_syrk(int n, int m, double alpha, double beta) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) C[i][j] *= beta;
        for (int k = 0; k < m; k++) {
            for (int j = 0; j <= i; j++) {
                C[i][j] += alpha * A[i][k] * A[j][k];
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < M; j++) A[i][j] = (double)((i * j + 1) % 16) * 0.0625;
        for (int j = 0; j < N; j++) C[i][j] = (double)((i + j) % 8) * 0.125;
    }
    for (int rep = 0; rep < 6; rep++) {
        kernel_syrk(N, M, 1.5, 0.75);
    }
    double checksum = 0.0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j <= i; j++)
            checksum += C[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
