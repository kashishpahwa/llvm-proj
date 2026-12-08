#include <stdio.h>
#include <stdlib.h>

#define NX 512
#define NY 512
#define TMAX 140

static double ex[NX][NY];
static double ey[NX][NY];
static double hz[NX][NY];
static double fict[TMAX];

__attribute__((noinline))
static void kernel_fdtd_2d(int tmax, int nx, int ny) {
    for (int t = 0; t < tmax; t++) {
        for (int j = 0; j < ny; j++) ey[0][j] = fict[t];
        for (int i = 1; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                ey[i][j] = ey[i][j] - 0.5 * (hz[i][j] - hz[i - 1][j]);
            }
        }
        for (int i = 0; i < nx; i++) {
            for (int j = 1; j < ny; j++) {
                ex[i][j] = ex[i][j] - 0.5 * (hz[i][j] - hz[i][j - 1]);
            }
        }
        for (int i = 0; i < nx - 1; i++) {
            for (int j = 0; j < ny - 1; j++) {
                hz[i][j] = hz[i][j] - 0.7 * (ex[i][j + 1] - ex[i][j] + ey[i + 1][j] - ey[i][j]);
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < TMAX; i++) fict[i] = (double)(i % 16) * 0.0625;
    for (int i = 0; i < NX; i++) {
        for (int j = 0; j < NY; j++) {
            ex[i][j] = (double)((i * (j + 1)) % 16) * 0.0625;
            ey[i][j] = (double)((i * (j + 2)) % 16) * 0.0625;
            hz[i][j] = (double)((i * (j + 3)) % 16) * 0.0625;
        }
    }
    kernel_fdtd_2d(TMAX, NX, NY);
    double checksum = 0.0;
    for (int i = 0; i < NX; i++)
        for (int j = 0; j < NY; j++)
            checksum += ex[i][j] + ey[i][j] + hz[i][j];
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
