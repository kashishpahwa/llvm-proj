#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 320

static double A[N][N];

__attribute__((noinline))
static void init_spd(int n) {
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
static void kernel_cholesky(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            for (int k = 0; k < j; k++) {
                A[i][j] -= A[i][k] * A[j][k];
            }
            A[i][j] /= A[j][j];
        }
        for (int k = 0; k < i; k++) {
            A[i][i] -= A[i][k] * A[i][k];
        }
        A[i][i] = sqrt(A[i][i]);
    }
}

int main(void) {
    double checksum = 0.0;
    for (int rep = 0; rep < 15; rep++) {
        init_spd(N);
        kernel_cholesky(N);
        for (int i = 0; i < N; i++) checksum += A[i][i];
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
