#ifndef ANANKE_DASHBOARD_H
#define ANANKE_DASHBOARD_H

#include <stddef.h>

typedef struct {
    char *name;
    char *path;
    char *created;
    char *cloned_from;
    char *file;
    int attached;
} AnankeDashboardSandbox;

int ananke_dashboard_sandboxes(const char *home, AnankeDashboardSandbox **sandboxes,
                               size_t *count, char *error, size_t error_size);
void ananke_dashboard_sandboxes_free(AnankeDashboardSandbox *sandboxes, size_t count);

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

/* Collects a configured installation under its disk quota. It removes only
 * eligible cache/checkpoint files and otherwise writes verified session
 * archives; it never automatically deletes a group. */
int ananke_dashboard_disk_collect_json(const char *home, const char *name,
                                       const char *moirae, const char *moirai,
                                       double quota_gib, char **reply,
                                       char *error, size_t error_size);
int ananke_dashboard_disk_report_json(const char *home, const char *name,
                                      const char *moirae, const char *moirai,
                                      unsigned long long quota, char **reply,
                                      char *error, size_t error_size);

/* Lists saved conversations as JSON. Prompt operations require an idle,
 * replayable record and atomically invalidate its engine links. */
char *ananke_dashboard_conversations(const char *moirai, size_t limit,
                                    char *error, size_t error_size);
char *ananke_dashboard_session_prompt(const char *moirai, const char *id,
                                     char *error, size_t error_size);
int ananke_dashboard_session_prompt_set(const char *moirai, const char *id,
                                        const char *text, char *error,
                                        size_t error_size);

int ananke_dashboard_clone(const char *home, const char *name,
                           const char *destination,
                           const char *source_moirae, const char *source_moirai,
                           char *error, size_t error_size);

/* Resolve a sandbox by its declared registry name. Unreadable or malformed
 * registration files are skipped as in the Python dashboard. Returns a
 * malloc-owned registered root (native operations reject relative paths when
 * execution is unsafe) and writes its attached flag.
 */
char *ananke_dashboard_sandbox_root(const char *home, const char *name, int *attached,
                                    char *error, size_t error_size);

#endif
