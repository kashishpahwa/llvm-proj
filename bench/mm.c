#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define N 512

static double A[N][N];
static double B[N][N];
static double C[N][N];

__attribute__((noinline))
static void matmul(int n) {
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
            A[i][j] = (double)((i * 3 + j * 5) % 16) * 0.125;
            B[i][j] = (double)((i * 7 + j * 2) % 16) * 0.125;
            C[i][j] = 0.0;
        }
    }

    for (int rep = 0; rep < 3; rep++) {
        matmul(N);
        A[rep % N][(rep * 7) % N] += 0.25;
    }

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            checksum += C[i][j] * ((i + j) % 2 == 0 ? 1.0 : -0.5);
        }
    }

    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
