#include <stdio.h>
#include <stdlib.h>

#define M 280
#define N 320

static double data[N][M];
static double cov[M][M];
static double mean[M];

__attribute__((noinline))
static void kernel_covariance_col(int m, int n) {
    for (int j = 0; j < m; j++) mean[j] = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) mean[j] += data[i][j];
    }
    for (int j = 0; j < m; j++) mean[j] /= (double)n;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) data[i][j] -= mean[j];
    }
    for (int i = 0; i < m; i++) {
        for (int j = i; j < m; j++) cov[i][j] = 0.0;
        for (int k = 0; k < n; k++) {
            double dki = data[k][i];
            for (int j = i; j < m; j++) cov[i][j] += dki * data[k][j];
        }
        for (int j = i; j < m; j++) {
            cov[i][j] /= (double)(n - 1);
            cov[j][i] = cov[i][j];
        }
    }
}

int main(void) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++)
            data[i][j] = (double)((i * j + 3) % 16) * 0.0625;

    for (int rep = 0; rep < 6; rep++) {
        kernel_covariance_col(M, N);
        data[rep % N][(rep * 5) % M] += 0.25;
    }
    double checksum = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < M; j++)
            checksum += cov[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
