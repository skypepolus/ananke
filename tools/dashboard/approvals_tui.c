#define _POSIX_C_SOURCE 200809L
#include "ananke_dashboard.h"
#include "json.h"

#include <curses.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>

static void safe_line(int row, int width, const char *text) {
    mbstate_t state = {0};
    int column = 0;
    if (!text || width <= 0) return;
    move(row, 0);
    while (*text && column < width) {
        wchar_t character;
        size_t n = mbrtowc(&character, text, MB_CUR_MAX, &state);
        if (n == (size_t)-1 || n == (size_t)-2) {
            memset(&state, 0, sizeof state);
            addch('?');
            ++text;
        } else if (!n) break;
        else {
            if (iswcntrl(character)) addch(' ');
            else addnstr(text, (int)n);
            text += n;
        }
        ++column;
    }
}

static const char *string_member(const JVal *value, const char *key) {
    const char *text = json_str(json_get(value, key));
    return text ? text : "";
}

static JVal *read_approvals(const char *socket_path, char *message, size_t size) {
    char *text = ananke_dashboard_approvals(socket_path, NULL, NULL, message, size);
    if (!text) return NULL;
    JVal *result = json_parse(text, strlen(text));
    free(text);
    if (!result) snprintf(message, size, "cannot parse approval reply");
    return result;
}

static void draw(const JVal *reply, size_t selected, const char *message) {
    int rows, columns, row = 2;
    char line[1024];
    const JVal *items = json_get(reply, "approvals");
    getmaxyx(stdscr, rows, columns);
    erase();
    if (rows < 4 || columns < 2) {
        refresh();
        return;
    }
    attron(A_REVERSE);
    safe_line(0, columns - 1, " Native approvals (experimental) ");
    attroff(A_REVERSE);
    size_t count = items && items->type == J_ARR ? items->count : 0;
    size_t first = 0;
    int visible = rows / 2 - 2;
    if (visible < 1) visible = 1;
    if (selected >= (size_t)visible) first = selected - (size_t)visible + 1;
    for (size_t i = first; i < count && row < 2 + visible; ++i, ++row) {
        const JVal *item = items->items[i];
        snprintf(line, sizeof line, "%s %s %s %s", i == selected ? ">" : " ",
                 string_member(item, "id"), string_member(item, "tool"), string_member(item, "summary"));
        if (i == selected) attron(A_REVERSE);
        safe_line(row, columns - 1, line);
        if (i == selected) attroff(A_REVERSE);
    }
    if (!count) safe_line(row++, columns - 1, "No pending approvals.");
    if (count && selected < count && row < rows - 3) {
        const char *detail = string_member(items->items[selected], "detail");
        safe_line(row++, columns - 1, "Detail:");
        while (*detail && row < rows - 3) {
            const char *end = strchr(detail, '\n');
            size_t length = end ? (size_t)(end - detail) : strlen(detail);
            if (length >= sizeof line) length = sizeof line - 1;
            memcpy(line, detail, length);
            line[length] = '\0';
            safe_line(row++, columns - 1, line);
            if (!end) break;
            detail = end + 1;
        }
    }
    safe_line(rows - 2, columns - 1, message);
    safe_line(rows - 1, columns - 1, "up/down select  y approve  n deny  s suspend  g refresh  q quit");
    refresh();
}

int main(int argc, char **argv) {
    char message[512] = "";
    size_t selected = 0;
    JVal *reply;
    if (argc != 3 || strcmp(argv[1], "--socket")) {
        fprintf(stderr, "usage: ananke-approvals --socket PATH\n");
        return 2;
    }
    setlocale(LC_ALL, "");
    reply = read_approvals(argv[2], message, sizeof message);
    if (!reply) {
        fprintf(stderr, "ananke-approvals: %s\n", message);
        return 1;
    }
    if (!initscr()) {
        json_free(reply);
        fprintf(stderr, "ananke-approvals: cannot initialize terminal\n");
        return 1;
    }
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);
    timeout(2000);
    for (;;) {
        const JVal *items = json_get(reply, "approvals");
        size_t count = items && items->type == J_ARR ? items->count : 0;
        if (selected >= count) selected = count ? count - 1 : 0;
        draw(reply, selected, message);
        int key = getch();
        if (key == 'q' || key == 27) break;
        if (key == KEY_UP || key == 'k') {
            if (selected) --selected;
            continue;
        }
        if (key == KEY_DOWN || key == 'j') {
            if (selected + 1 < count) ++selected;
            continue;
        }
        if ((key == 'y' || key == 'n' || key == 's') && count) {
            const char *id = string_member(items->items[selected], "id");
            const char *decision = key == 'y' ? "approve" : key == 'n' ? "deny" : "suspend";
            char *answer = ananke_dashboard_approvals(argv[2], id, decision, message, sizeof message);
            if (answer) {
                snprintf(message, sizeof message, "Answered %s: %s", id, decision);
                free(answer);
            }
        }
        if (key == ERR || key == 'g' || key == 'y' || key == 'n' || key == 's') {
            char error[512] = "";
            char selected_id[17] = "";
            if (count) snprintf(selected_id, sizeof selected_id, "%s",
                                string_member(items->items[selected], "id"));
            JVal *next = read_approvals(argv[2], error, sizeof error);
            if (next) {
                json_free(reply);
                reply = next;
                const JVal *updated = json_get(reply, "approvals");
                if (updated && updated->type == J_ARR) {
                    for (size_t i = 0; i < updated->count; ++i) {
                        if (!strcmp(selected_id, string_member(updated->items[i], "id"))) {
                            selected = i;
                            break;
                        }
                    }
                }
            } else snprintf(message, sizeof message, "%s", error);
        }
    }
    endwin();
    json_free(reply);
    return 0;
}
