#define _POSIX_C_SOURCE 200809L
#include "ananke_dashboard.h"
#include "json.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#define MAX_FRAME (32u * 1024u * 1024u)

static void failure(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
}

static int transfer(int fd, void *data, size_t size, int sending) {
    char *cursor = data;
    while (size) {
        ssize_t count;
        if (sending) {
#ifdef MSG_NOSIGNAL
            count = send(fd, cursor, size, MSG_NOSIGNAL);
#else
            count = send(fd, cursor, size, 0);
#endif
        } else count = recv(fd, cursor, size, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            if (!count) errno = ECONNRESET;
            return -1;
        }
        cursor += count;
        size -= (size_t)count;
    }
    return 0;
}

char *ananke_dashboard_approvals(const char *socket_path, const char *id,
                                 const char *decision, char *error, size_t error_size) {
    struct sockaddr_un address = {0};
    struct timeval timeout = {10, 0};
    char request[160], upper_id[17];
    char *reply = NULL;
    JVal *parsed = NULL;
    int fd = -1;
    uint32_t length;
    if (error && error_size) error[0] = '\0';
    if (!socket_path || socket_path[0] != '/' || strlen(socket_path) >= sizeof address.sun_path) {
        failure(error, error_size, "socket path must be absolute and fit in a Unix socket");
        return NULL;
    }
    if (decision) {
        if (strcmp(decision, "approve") && strcmp(decision, "deny") && strcmp(decision, "suspend")) {
            failure(error, error_size, "an answer is approve, deny or suspend");
            return NULL;
        }
        if (!id || strlen(id) != 16) {
            failure(error, error_size, "an approval ID is 16 hexadecimal digits");
            return NULL;
        }
        for (size_t i = 0; i < 16; ++i) {
            if (!isxdigit((unsigned char)id[i])) {
                failure(error, error_size, "an approval ID is 16 hexadecimal digits");
                return NULL;
            }
            upper_id[i] = (char)toupper((unsigned char)id[i]);
        }
        upper_id[16] = '\0';
    } else if (id) {
        failure(error, error_size, "an approval ID requires a decision");
        return NULL;
    }
    int request_size = decision ?
        snprintf(request, sizeof request, "{\"v\":1,\"op\":\"approval.decide\",\"id\":\"%s\","
                 "\"decision\":\"%s\",\"by\":\"dashboard\"}", upper_id, decision) :
        snprintf(request, sizeof request, "{\"v\":1,\"op\":\"approval.list\"}");
    if (request_size < 0 || (size_t)request_size >= sizeof request) {
        failure(error, error_size, "cannot construct approval request");
        goto done;
    }
    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) goto system_error;
#ifdef SO_NOSIGPIPE
    {
        int enabled = 1;
        if (setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof enabled)) goto system_error;
    }
#endif
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout)) goto system_error;
    address.sun_family = AF_UNIX;
    memcpy(address.sun_path, socket_path, strlen(socket_path) + 1);
    if (connect(fd, (struct sockaddr *)&address, sizeof address)) goto system_error;
    length = htonl((uint32_t)request_size);
    if (transfer(fd, &length, sizeof length, 1) || transfer(fd, request, (size_t)request_size, 1) ||
        transfer(fd, &length, sizeof length, 0)) goto system_error;
    length = ntohl(length);
    if (!length || length > MAX_FRAME) {
        failure(error, error_size, "the gateway sent an invalid frame length");
        goto done;
    }
    reply = malloc((size_t)length + 1);
    if (!reply) goto system_error;
    if (transfer(fd, reply, length, 0)) goto system_error;
    reply[length] = '\0';
    parsed = json_parse(reply, length);
    const JVal *ok = json_get(parsed, "ok");
    if (!parsed || parsed->type != J_OBJ || !ok || ok->type != J_BOOL) {
        failure(error, error_size, "the gateway sent an invalid reply");
        goto done;
    }
    if (!ok->boolean) {
        const JVal *details = json_get(parsed, "error");
        const char *code = json_str(json_get(details, "code"));
        const char *message = json_str(json_get(details, "message"));
        if (error && error_size)
            snprintf(error, error_size, "%s: %s", code ? code : "gateway error",
                     message ? message : "the gateway refused the request");
        goto done;
    }
    const JVal *value = json_get(parsed, decision ? "approval" : "approvals");
    if (!value || value->type != (decision ? J_OBJ : J_ARR)) {
        failure(error, error_size, "the gateway sent an invalid approval reply");
        goto done;
    }
    json_free(parsed);
    close(fd);
    return reply;

system_error:
    if (error && error_size) snprintf(error, error_size, "cannot reach the gateway: %s", strerror(errno));
done:
    json_free(parsed);
    free(reply);
    if (fd >= 0) close(fd);
    return NULL;
}
