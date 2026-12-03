#ifndef ANANKE_DASHBOARD_H
#define ANANKE_DASHBOARD_H

#include <stddef.h>

/* Returns a malloc-owned JSON reply on success; free it with free().
 * On failure returns NULL and writes a message to error, if provided.
 * A NULL decision lists approvals; otherwise id and decision answer one.
 */
char *ananke_dashboard_approvals(const char *socket_path, const char *id,
                                 const char *decision, char *error, size_t error_size);

/* home is the Ananke state directory. Returned prompt is malloc-owned.
 * The setter returns 1 for a saved prompt, 0 for a cleared prompt, or -1 on error.
 */
char *ananke_dashboard_prompt_get(const char *home, const char *name,
                                  char *error, size_t error_size);
int ananke_dashboard_prompt_set(const char *home, const char *name, const char *text,
                                char *error, size_t error_size);

/* Read a canonical <name>.toml registration in the supported flat format.
 * Returns a malloc-owned absolute root and writes its attached flag. This is
 * not yet equivalent to the dashboard's scan-by-declared-name registry.
 */
char *ananke_dashboard_sandbox_root(const char *home, const char *name, int *attached,
                                    char *error, size_t error_size);

#endif
