#define _POSIX_C_SOURCE 200809L

#include "ipc/shm_ring.h"

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static atomic_uint_fast64_t g_shm_nonce = 1;

static bool is_valid_ring_capacity(uint32_t cap) {
    return cap >= 2u && cap <= SHM_RING_CAPACITY && ((cap & (cap - 1u)) == 0u);
}

int shm_ring_create_with_capacity(ShmRingHandle* out,
                                  uint32_t num_producers,
                                  uint32_t capacity,
                                  bool unlink_immediately) {
    if (!out || num_producers == 0u || !is_valid_ring_capacity(capacity)) {
        errno = EINVAL;
        return -1;
    }
    memset(out, 0, sizeof(*out));

    const uint64_t nonce = atomic_fetch_add(&g_shm_nonce, 1u);
    const int n = snprintf(out->shm_name,
                           sizeof(out->shm_name),
                           "/belady_shm_%ld_%llu",
                           (long)getpid(),
                           (unsigned long long)nonce);
    if (n <= 0 || (size_t)n >= sizeof(out->shm_name)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    const int fd = shm_open(out->shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        return -1;
    }

    if (ftruncate(fd, (off_t)sizeof(ShmRingBuffer)) != 0) {
        const int saved = errno;
        close(fd);
        shm_unlink(out->shm_name);
        errno = saved;
        return -1;
    }

    void* ptr = mmap(NULL, sizeof(ShmRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int map_err = errno;
    close(fd);
    if (ptr == MAP_FAILED) {
        shm_unlink(out->shm_name);
        errno = map_err;
        return -1;
    }

    ShmRingBuffer* r = (ShmRingBuffer*)ptr;
    memset(r, 0, sizeof(ShmRingBuffer));

    pthread_mutexattr_t mattr;
    pthread_condattr_t cattr;
    if (pthread_mutexattr_init(&mattr) != 0) {
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
    if (pthread_mutexattr_setpshared(&mattr, PTHREAD_PROCESS_SHARED) != 0) {
        pthread_mutexattr_destroy(&mattr);
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
#ifndef NDEBUG
    (void)pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_ERRORCHECK);
#else
    (void)pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_NORMAL);
#endif

    if (pthread_mutex_init(&r->lock, &mattr) != 0) {
        pthread_mutexattr_destroy(&mattr);
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
    pthread_mutexattr_destroy(&mattr);

    if (pthread_condattr_init(&cattr) != 0) {
        pthread_mutex_destroy(&r->lock);
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
    if (pthread_condattr_setpshared(&cattr, PTHREAD_PROCESS_SHARED) != 0 ||
        pthread_cond_init(&r->not_full, &cattr) != 0) {
        pthread_condattr_destroy(&cattr);
        pthread_mutex_destroy(&r->lock);
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
    if (pthread_cond_init(&r->not_empty, &cattr) != 0) {
        pthread_cond_destroy(&r->not_full);
        pthread_condattr_destroy(&cattr);
        pthread_mutex_destroy(&r->lock);
        munmap(ptr, sizeof(ShmRingBuffer));
        shm_unlink(out->shm_name);
        return -1;
    }
    pthread_condattr_destroy(&cattr);

    r->magic = SHM_RING_MAGIC;
    r->version = SHM_RING_VERSION;
    r->capacity = capacity;
    r->mask = capacity - 1u;
    r->total_producers = num_producers;
    r->active_producers = num_producers;
    r->shutdown_requested = 0u;

    out->ring = r;
    out->is_owner = true;
    out->unlinked = false;

    if (unlink_immediately) {
        (void)shm_ring_unlink(out);
    }
    return 0;
}

int shm_ring_attach(ShmRingHandle* out, const char* shm_name) {
    if (!out || !shm_name || shm_name[0] != '/') {
        errno = EINVAL;
        return -1;
    }
    memset(out, 0, sizeof(*out));

    const int fd = shm_open(shm_name, O_RDWR, 0);
    if (fd < 0) {
        return -1;
    }

    void* ptr = mmap(NULL, sizeof(ShmRingBuffer), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int map_err = errno;
    close(fd);
    if (ptr == MAP_FAILED) {
        errno = map_err;
        return -1;
    }

    ShmRingBuffer* r = (ShmRingBuffer*)ptr;
    if (r->magic != SHM_RING_MAGIC || r->version != SHM_RING_VERSION ||
        !is_valid_ring_capacity(r->capacity)) {
        munmap(ptr, sizeof(ShmRingBuffer));
        errno = EPROTO;
        return -1;
    }

    out->ring = r;
    snprintf(out->shm_name, sizeof(out->shm_name), "%s", shm_name);
    out->is_owner = false;
    out->unlinked = true; /* Non-owner never unlinks */
    return 0;
}

int shm_ring_unlink(ShmRingHandle* handle) {
    if (!handle || handle->unlinked || handle->shm_name[0] == '\0') {
        return 0;
    }
    const int rc = shm_unlink(handle->shm_name);
    handle->unlinked = true;
    return (rc == 0 || errno == ENOENT) ? 0 : -1;
}

void shm_ring_destroy(ShmRingHandle* handle) {
    if (!handle) return;
    if (handle->ring != NULL) {
        if (handle->is_owner) {
            pthread_cond_destroy(&handle->ring->not_empty);
            pthread_cond_destroy(&handle->ring->not_full);
            pthread_mutex_destroy(&handle->ring->lock);
        }
        munmap(handle->ring, sizeof(ShmRingBuffer));
        handle->ring = NULL;
    }
    if (handle->is_owner && !handle->unlinked && handle->shm_name[0] != '\0') {
        shm_unlink(handle->shm_name);
        handle->unlinked = true;
    }
}

int shm_ring_push_batch(ShmRingBuffer* r, const TraceRecord* recs, size_t count) {
    if (!r || (!recs && count > 0u)) {
        return -1;
    }
    size_t pushed = 0u;
    while (pushed < count) {
        pthread_mutex_lock(&r->lock);
        while (!r->shutdown_requested && (r->write_idx - r->read_idx) >= (uint64_t)r->capacity) {
            r->producer_wait_events++;
            pthread_cond_wait(&r->not_full, &r->lock);
        }
        if (r->shutdown_requested) {
            pthread_mutex_unlock(&r->lock);
            return -1;
        }
        const size_t avail = (size_t)((uint64_t)r->capacity - (r->write_idx - r->read_idx));
        const size_t remaining = count - pushed;
        const size_t chunk = (remaining < avail) ? remaining : avail;
        for (size_t i = 0; i < chunk; ++i) {
            r->slots[(r->write_idx + i) & (uint64_t)r->mask] = recs[pushed + i];
        }
        r->write_idx += chunk;
        r->total_enqueued += chunk;
        pushed += chunk;
        pthread_cond_signal(&r->not_empty);
        pthread_mutex_unlock(&r->lock);
    }
    return 0;
}

void shm_ring_producer_done(ShmRingBuffer* r) {
    if (!r) return;
    pthread_mutex_lock(&r->lock);
    if (r->active_producers > 0u) {
        r->active_producers--;
    }
    pthread_cond_broadcast(&r->not_empty);
    pthread_mutex_unlock(&r->lock);
}

size_t shm_ring_pop_batch(ShmRingBuffer* r, TraceRecord* out_buf, size_t max_count) {
    if (!r || !out_buf || max_count == 0u) {
        return 0u;
    }
    pthread_mutex_lock(&r->lock);
    while ((r->write_idx == r->read_idx) && r->active_producers > 0u && !r->shutdown_requested) {
        r->consumer_wait_events++;
        pthread_cond_wait(&r->not_empty, &r->lock);
    }

    if (r->write_idx == r->read_idx) {
        pthread_mutex_unlock(&r->lock);
        return 0u;
    }

    const size_t avail = (size_t)(r->write_idx - r->read_idx);
    const size_t chunk = (avail < max_count) ? avail : max_count;
    for (size_t i = 0; i < chunk; ++i) {
        out_buf[i] = r->slots[(r->read_idx + i) & (uint64_t)r->mask];
    }
    r->read_idx += chunk;
    r->total_dequeued += chunk;
    pthread_cond_broadcast(&r->not_full);
    pthread_mutex_unlock(&r->lock);
    return chunk;
}

void shm_ring_request_shutdown(ShmRingBuffer* r) {
    if (!r) return;
    pthread_mutex_lock(&r->lock);
    r->shutdown_requested = 1u;
    pthread_cond_broadcast(&r->not_full);
    pthread_cond_broadcast(&r->not_empty);
    pthread_mutex_unlock(&r->lock);
}
