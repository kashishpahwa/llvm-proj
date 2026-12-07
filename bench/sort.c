#include <stdio.h>
#include <stdint.h>

#define ARR_SIZE 100000

static uint32_t arr[ARR_SIZE];
static uint32_t tmp[ARR_SIZE];

__attribute__((noinline))
static void insertion_sort(uint32_t *a, int left, int right) {
    for (int i = left + 1; i <= right; i++) {
        uint32_t key = a[i];
        int j = i - 1;
        while (j >= left && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

__attribute__((noinline))
static void merge(uint32_t *a, uint32_t *t, int left, int mid, int right) {
    int i = left, j = mid + 1, k = left;
    while (i <= mid && j <= right) {
        if (a[i] <= a[j]) t[k++] = a[i++];
        else t[k++] = a[j++];
    }
    while (i <= mid) t[k++] = a[i++];
    while (j <= right) t[k++] = a[j++];
    for (int p = left; p <= right; p++) a[p] = t[p];
}

static void merge_sort(uint32_t *a, uint32_t *t, int left, int right) {
    if (right - left <= 24) {
        insertion_sort(a, left, right);
        return;
    }
    int mid = left + (right - left) / 2;
    merge_sort(a, t, left, mid);
    merge_sort(a, t, mid + 1, right);
    merge(a, t, left, mid, right);
}

int main(void) {
    uint64_t total_checksum = 0;
    uint32_t seed = 0x12345678u;

    for (int rep = 0; rep < 35; rep++) {
        for (int i = 0; i < ARR_SIZE; i++) {
            seed = seed * 1664525u + 1013904223u;
            arr[i] = seed;
        }
        merge_sort(arr, tmp, 0, ARR_SIZE - 1);
        for (int i = 0; i < ARR_SIZE; i += 97) {
            total_checksum = total_checksum * 1315423911ULL + arr[i];
        }
    }

    printf("CHECKSUM: %llu\n", (unsigned long long)total_checksum);
    return 0;
}
