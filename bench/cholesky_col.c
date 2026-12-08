#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 320

static double A[N][N];

__attribute__((noinline))
static void init_spd_col(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double v = (double)((i + j) % 8) * 0.03125;
            A[i][j] = v;
            A[j][i] = v;
        }
        A[i][i] = (double)n * 2.0 + (double)(i % 16);
    }
}

__attribute__((noinline))
static void kernel_cholesky_col(int n) {
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < j; k++) {
            A[j][j] -= A[j][k] * A[j][k];
        }
        A[j][j] = sqrt(A[j][j]);
        for (int i = j + 1; i < n; i++) {
            for (int k = 0; k < j; k++) {
                A[i][j] -= A[i][k] * A[j][k];
            }
            A[i][j] /= A[j][j];
        }
    }
}

int main(void) {
    double checksum = 0.0;
    for (int rep = 0; rep < 15; rep++) {
        init_spd_col(N);
        kernel_cholesky_col(N);
        for (int i = 0; i < N; i++) checksum += A[i][i];
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
