#ifndef ANANKE_DASHBOARD_DISK_H
#define ANANKE_DASHBOARD_DISK_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t before;
    uint64_t after;
    uint64_t quota;
    uint64_t cache;
    char *caches;
    char *archived;
    char *skipped;
} AnankeDiskResult;

int ananke_dashboard_disk_collect(const char *home, const char *name,
                                  const char *moirae, const char *moirai,
                                  uint64_t quota, int dry_run,
                                  AnankeDiskResult *result,
                                  char *error, size_t error_size);
uint64_t ananke_dashboard_kv_limit(const AnankeDiskResult *result);
void ananke_dashboard_disk_free(AnankeDiskResult *result);

#endif
