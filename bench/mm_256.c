#include <stdio.h>
#include <stdlib.h>

#define N 256

static double A[N][N];
static double B[N][N];
static double C[N][N];

__attribute__((noinline))
static void matmul_small(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)((i * 5 + j * 3) % 16) * 0.125;
            B[i][j] = (double)((i * 2 + j * 9) % 16) * 0.125;
        }
    }
    for (int rep = 0; rep < 12; rep++) {
        matmul_small(N);
        A[rep % N][(rep * 5) % N] += 0.125;
    }
    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            checksum += C[i][j];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
