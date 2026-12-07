#include <stdio.h>
#include <stdlib.h>

#define NI 512
#define NJ 512
#define NK 512

static double A[NI][NK];
static double B[NK][NJ];
static double C[NI][NJ];

__attribute__((noinline))
static void kernel_gemm(int ni, int nj, int nk, double alpha, double beta) {
    for (int i = 0; i < ni; i++) {
        for (int j = 0; j < nj; j++) {
            C[i][j] *= beta;
        }
        for (int k = 0; k < nk; k++) {
            for (int j = 0; j < nj; j++) {
                C[i][j] += alpha * A[i][k] * B[k][j];
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < NI; i++) {
        for (int j = 0; j < NJ; j++) {
            C[i][j] = (double)((i * j + 1) % 8) * 0.125;
        }
    }
    for (int i = 0; i < NI; i++) {
        for (int k = 0; k < NK; k++) {
            A[i][k] = (double)((i * (k + 1)) % 16) * 0.0625;
        }
    }
    for (int k = 0; k < NK; k++) {
        for (int j = 0; j < NJ; j++) {
            B[k][j] = (double)(((k + 2) * j) % 16) * 0.0625;
        }
    }

    for (int rep = 0; rep < 3; rep++) {
        kernel_gemm(NI, NJ, NK, 1.5, 0.75);
    }

    double checksum = 0.0;
    for (int i = 0; i < NI; i++) {
        for (int j = 0; j < NJ; j++) {
            checksum += C[i][j];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
