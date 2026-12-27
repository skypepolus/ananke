#ifndef ANANKE_DASHBOARD_TRANSFER_H
#define ANANKE_DASHBOARD_TRANSFER_H

#include <stddef.h>

int ananke_dashboard_export(const char *home, const char *name,
                            const char *moirae, const char *moirai,
                            const char *destination, int archive,
                            int conversations, int settings,
                            char *error, size_t error_size);
int ananke_dashboard_inspect_export(const char *source, const char *moirae,
                                    char **reply, char *error, size_t error_size);
int ananke_dashboard_import(const char *home, const char *name,
                            const char *destination, const char *source,
                            const char *source_moirae, const char *source_moirai,
                            char **reply, char *error, size_t error_size);
int ananke_dashboard_restore(const char *home, const char *name,
                             const char *id, const char *moirae,
                             const char *moirai, char **reply,
                             char *error, size_t error_size);

#endif
