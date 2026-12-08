#include <stdio.h>
#include <stdlib.h>

#define NR 48
#define NQ 48
#define NP 64

static double A[NR][NQ][NP];
static double C4[NP][NP];
static double sum[NP];

__attribute__((noinline))
static void kernel_doitgen_col(int nr, int nq, int np) {
    for (int r = 0; r < nr; r++) {
        for (int q = 0; q < nq; q++) {
            for (int p = 0; p < np; p++) sum[p] = 0.0;
            for (int s = 0; s < np; s++) {
                double a = A[r][q][s];
                for (int p = 0; p < np; p++) {
                    sum[p] += a * C4[s][p];
                }
            }
            for (int p = 0; p < np; p++) A[r][q][p] = sum[p];
        }
    }
}

int main(void) {
    for (int r = 0; r < NR; r++)
        for (int q = 0; q < NQ; q++)
            for (int p = 0; p < NP; p++)
                A[r][q][p] = (double)((r * q + p) % 16) * 0.03125;
    for (int i = 0; i < NP; i++)
        for (int j = 0; j < NP; j++)
            C4[i][j] = (double)((i + j) % 8) * 0.015625;

    for (int rep = 0; rep < 12; rep++) {
        kernel_doitgen_col(NR, NQ, NP);
    }
    double checksum = 0.0;
    for (int r = 0; r < NR; r++)
        for (int q = 0; q < NQ; q++)
            for (int p = 0; p < NP; p++)
                checksum += A[r][q][p];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
