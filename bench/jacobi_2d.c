#include <stdio.h>
#include <stdlib.h>

#define N 1024
#define TSTEPS 180

static double A[N][N];
static double B[N][N];

__attribute__((noinline))
static void kernel_jacobi_2d(int tsteps, int n) {
    for (int t = 0; t < tsteps; t++) {
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                B[i][j] = 0.2 * (A[i][j] + A[i][j - 1] + A[i][j + 1] + A[i + 1][j] + A[i - 1][j]);
            }
        }
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                A[i][j] = 0.2 * (B[i][j] + B[i][j - 1] + B[i][j + 1] + B[i + 1][j] + B[i - 1][j]);
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)((i * (j + 2) + 2) % 32) / 16.0;
            B[i][j] = (double)((i * (j + 3) + 3) % 32) / 16.0;
        }
    }

    kernel_jacobi_2d(TSTEPS, N);

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            checksum += A[i][j];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
