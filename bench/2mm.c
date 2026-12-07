#include <stdio.h>
#include <stdlib.h>

#define NI 384
#define NJ 384
#define NK 384
#define NL 384

static double tmp[NI][NJ];
static double A[NI][NK];
static double B[NK][NJ];
static double C[NJ][NL];
static double D[NI][NL];

__attribute__((noinline))
static void kernel_2mm(int ni, int nj, int nk, int nl, double alpha, double beta) {
    for (int i = 0; i < ni; i++) {
        for (int j = 0; j < nj; j++) {
            tmp[i][j] = 0.0;
            for (int k = 0; k < nk; k++) {
                tmp[i][j] += alpha * A[i][k] * B[k][j];
            }
        }
    }
    for (int i = 0; i < ni; i++) {
        for (int j = 0; j < nl; j++) {
            D[i][j] *= beta;
            for (int k = 0; k < nj; k++) {
                D[i][j] += tmp[i][k] * C[k][j];
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < NI; i++)
        for (int j = 0; j < NK; j++)
            A[i][j] = (double)((i * j + 1) % 16) * 0.0625;
    for (int i = 0; i < NK; i++)
        for (int j = 0; j < NJ; j++)
            B[i][j] = (double)((i * (j + 1)) % 16) * 0.0625;
    for (int i = 0; i < NJ; i++)
        for (int j = 0; j < NL; j++)
            C[i][j] = (double)(((i + 3) * (j + 1)) % 16) * 0.0625;
    for (int i = 0; i < NI; i++)
        for (int j = 0; j < NL; j++)
            D[i][j] = (double)((i + j) % 8) * 0.125;

    for (int rep = 0; rep < 3; rep++) {
        kernel_2mm(NI, NJ, NK, NL, 1.5, 0.5);
    }

    double checksum = 0.0;
    for (int i = 0; i < NI; i++)
        for (int j = 0; j < NL; j++)
            checksum += D[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
