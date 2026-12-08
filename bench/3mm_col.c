#include <stdio.h>
#include <stdlib.h>

#define N 240

static double A[N][N];
static double B[N][N];
static double C[N][N];
static double D[N][N];
static double E[N][N];
static double F[N][N];
static double G[N][N];

__attribute__((noinline))
static void kernel_3mm_col(int n) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += A[i][k] * B[k][j];
            E[i][j] = s;
        }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += C[i][k] * D[k][j];
            F[i][j] = s;
        }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += E[i][k] * F[k][j];
            G[i][j] = s;
        }
}

int main(void) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)((i * j + 1) % 16) * 0.03125;
            B[i][j] = (double)((i * (j + 2)) % 16) * 0.03125;
            C[i][j] = (double)(((i + 1) * j) % 16) * 0.03125;
            D[i][j] = (double)((i + j + 2) % 16) * 0.03125;
        }
    }
    for (int rep = 0; rep < 6; rep++) {
        kernel_3mm_col(N);
        A[rep % N][(rep * 3) % N] += 0.0625;
    }
    double checksum = 0.0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            checksum += G[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
