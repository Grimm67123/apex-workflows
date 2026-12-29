#define FUSE_USE_VERSION 35
#define _GNU_SOURCE
#include <curl/curl.h>
#include <errno.h>
#include <fuse3/fuse.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_FILES 16
#define BLK_SHIFT 21 /* 2 MiB blocks */
#define BLK_SIZE  (1UL << BLK_SHIFT)
#define CACHE_SLOTS 256 /* 512 MiB userspace block cache */

typedef struct {
    char name[256];
    char url[2048];
    off_t size;
} remote_file_t;

typedef struct {
    int file_idx;
    uint64_t blk_idx;
    uint64_t lru_tick;
    size_t valid_len;
    uint8_t *data;
    int valid;
} cache_slot_t;

static remote_file_t g_files[MAX_FILES];
static int g_nfiles = 0;
static cache_slot_t g_cache[CACHE_SLOTS];
static uint64_t g_tick = 0;
static pthread_mutex_t g_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_key_t g_curl_key;

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} write_ctx_t;

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t n = size * nmemb;
    write_ctx_t *ctx = (write_ctx_t *)userdata;
    if (ctx->len + n > ctx->cap) {
        size_t avail = (ctx->cap > ctx->len) ? (ctx->cap - ctx->len) : 0;
        if (avail > 0) {
            memcpy(ctx->buf + ctx->len, ptr, avail);
            ctx->len += avail;
        }
        return n;
    }
    memcpy(ctx->buf + ctx->len, ptr, n);
    ctx->len += n;
    return n;
}

static void curl_cleanup_tls(void *p) {
    if (p) curl_easy_cleanup((CURL *)p);
}

static CURL *get_tls_curl(void) {
    CURL *c = (CURL *)pthread_getspecific(g_curl_key);
    if (!c) {
        c = curl_easy_init();
        curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
        curl_easy_setopt(c, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 20L);
        curl_easy_setopt(c, CURLOPT_TIMEOUT, 120L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "Mozilla/5.0 (compatible; Apex-GGUF-FUSE/1.0)");
        curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
        pthread_setspecific(g_curl_key, c);
    }
    return c;
}

static int fetch_remote_size(const char *url, off_t *out_size) {
    CURL *c = curl_easy_init();
    if (!c) return -1;
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_NOBODY, 1L);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "Mozilla/5.0 (compatible; Apex-GGUF-FUSE/1.0)");
    CURLcode res = curl_easy_perform(c);
    curl_off_t cl = -1;
    if (res == CURLE_OK) {
        curl_easy_getinfo(c, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &cl);
    }
    curl_easy_cleanup(c);
    if (res != CURLE_OK || cl <= 0) return -1;
    *out_size = (off_t)cl;
    return 0;
}

static ssize_t http_range_fetch(int file_idx, off_t offset, size_t want, uint8_t *dst) {
    if (offset >= g_files[file_idx].size) return 0;
    if (offset + (off_t)want > g_files[file_idx].size) {
        want = (size_t)(g_files[file_idx].size - offset);
    }
    char range[64];
    snprintf(range, sizeof(range), "%lld-%lld", (long long)offset, (long long)(offset + (off_t)want - 1));

    for (int attempt = 0; attempt < 4; attempt++) {
        CURL *c = get_tls_curl();
        write_ctx_t ctx = {dst, 0, want};
        curl_easy_setopt(c, CURLOPT_URL, g_files[file_idx].url);
        curl_easy_setopt(c, CURLOPT_RANGE, range);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, write_cb);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &ctx);
        CURLcode res = curl_easy_perform(c);
        long http_code = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &http_code);
        if (res == CURLE_OK && (http_code == 206 || http_code == 200) && ctx.len > 0) {
            return (ssize_t)ctx.len;
        }
        usleep(200000 * (attempt + 1));
    }
    return -EIO;
}

static ssize_t read_block_cached(int file_idx, uint64_t blk_idx, size_t in_blk_off, size_t n, uint8_t *out) {
    pthread_mutex_lock(&g_cache_mu);
    for (int i = 0; i < CACHE_SLOTS; i++) {
        if (g_cache[i].valid && g_cache[i].file_idx == file_idx && g_cache[i].blk_idx == blk_idx) {
            g_cache[i].lru_tick = ++g_tick;
            size_t avail = (in_blk_off < g_cache[i].valid_len) ? (g_cache[i].valid_len - in_blk_off) : 0;
            size_t take = (n < avail) ? n : avail;
            if (take > 0) memcpy(out, g_cache[i].data + in_blk_off, take);
            pthread_mutex_unlock(&g_cache_mu);
            return (ssize_t)take;
        }
    }
    pthread_mutex_unlock(&g_cache_mu);

    uint8_t *tmp = (uint8_t *)malloc(BLK_SIZE);
    if (!tmp) return -ENOMEM;
    off_t blk_off = (off_t)(blk_idx << BLK_SHIFT);
    ssize_t got = http_range_fetch(file_idx, blk_off, BLK_SIZE, tmp);
    if (got < 0) {
        free(tmp);
        return got;
    }

    size_t avail = (in_blk_off < (size_t)got) ? ((size_t)got - in_blk_off) : 0;
    size_t take = (n < avail) ? n : avail;
    if (take > 0) memcpy(out, tmp + in_blk_off, take);

    pthread_mutex_lock(&g_cache_mu);
    int victim = 0;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < CACHE_SLOTS; i++) {
        if (!g_cache[i].valid) { victim = i; break; }
        if (g_cache[i].lru_tick < best_tick) { best_tick = g_cache[i].lru_tick; victim = i; }
    }
    if (!g_cache[victim].data) g_cache[victim].data = (uint8_t *)malloc(BLK_SIZE);
    if (g_cache[victim].data) {
        memcpy(g_cache[victim].data, tmp, (size_t)got);
        g_cache[victim].file_idx = file_idx;
        g_cache[victim].blk_idx = blk_idx;
        g_cache[victim].valid_len = (size_t)got;
        g_cache[victim].lru_tick = ++g_tick;
        g_cache[victim].valid = 1;
    }
    pthread_mutex_unlock(&g_cache_mu);
    free(tmp);
    return (ssize_t)take;
}

static int find_file(const char *path) {
    if (!path || path[0] != '/') return -1;
    const char *nm = path + 1;
    for (int i = 0; i < g_nfiles; i++) {
        if (strcmp(nm, g_files[i].name) == 0) return i;
    }
    return -1;
}

static int fs_getattr(const char *path, struct stat *st, struct fuse_file_info *fi) {
    (void)fi;
    memset(st, 0, sizeof(*st));
    if (strcmp(path, "/") == 0) {
        st->st_mode = S_IFDIR | 0555;
        st->st_nlink = 2;
        return 0;
    }
    int idx = find_file(path);
    if (idx < 0) return -ENOENT;
    st->st_mode = S_IFREG | 0444;
    st->st_nlink = 1;
    st->st_size = g_files[idx].size;
    return 0;
}

static int fs_readdir(const char *path, void *buf, fuse_fill_dir_t filler, off_t offset,
                      struct fuse_file_info *fi, enum fuse_readdir_flags flags) {
    (void)offset; (void)fi; (void)flags;
    if (strcmp(path, "/") != 0) return -ENOENT;
    filler(buf, ".", NULL, 0, 0);
    filler(buf, "..", NULL, 0, 0);
    for (int i = 0; i < g_nfiles; i++) {
        filler(buf, g_files[i].name, NULL, 0, 0);
    }
    return 0;
}

static int fs_open(const char *path, struct fuse_file_info *fi) {
    int idx = find_file(path);
    if (idx < 0) return -ENOENT;
    if ((fi->flags & O_ACCMODE) != O_RDONLY) return -EACCES;
    fi->fh = (uint64_t)idx;
    fi->keep_cache = 1;
    return 0;
}

static int fs_read(const char *path, char *buf, size_t size, off_t offset, struct fuse_file_info *fi) {
    int idx = fi ? (int)fi->fh : find_file(path);
    if (idx < 0 || idx >= g_nfiles) return -ENOENT;
    if (offset >= g_files[idx].size) return 0;
    if (offset + (off_t)size > g_files[idx].size) {
        size = (size_t)(g_files[idx].size - offset);
    }
    size_t done = 0;
    while (done < size) {
        off_t cur = offset + (off_t)done;
        uint64_t blk = (uint64_t)cur >> BLK_SHIFT;
        size_t in_blk = (size_t)(cur & (BLK_SIZE - 1));
        size_t chunk = BLK_SIZE - in_blk;
        if (chunk > size - done) chunk = size - done;
        ssize_t r = read_block_cached(idx, blk, in_blk, chunk, (uint8_t *)buf + done);
        if (r < 0) return (int)r;
        if (r == 0) break;
        done += (size_t)r;
    }
    return (int)done;
}

static const struct fuse_operations g_ops = {
    .getattr = fs_getattr,
    .readdir = fs_readdir,
    .open    = fs_open,
    .read    = fs_read,
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mountpoint> name1=url1 [name2=url2 ...]\n", argv[0]);
        return 1;
    }
    curl_global_init(CURL_GLOBAL_ALL);
    pthread_key_create(&g_curl_key, curl_cleanup_tls);

    const char *mnt = argv[1];
    for (int i = 2; i < argc && g_nfiles < MAX_FILES; i++) {
        char *eq = strchr(argv[i], '=');
        if (!eq) continue;
        size_t nlen = (size_t)(eq - argv[i]);
        if (nlen >= sizeof(g_files[g_nfiles].name)) nlen = sizeof(g_files[g_nfiles].name) - 1;
        memcpy(g_files[g_nfiles].name, argv[i], nlen);
        g_files[g_nfiles].name[nlen] = '\0';
        snprintf(g_files[g_nfiles].url, sizeof(g_files[g_nfiles].url), "%s", eq + 1);
        if (fetch_remote_size(g_files[g_nfiles].url, &g_files[g_nfiles].size) != 0) {
            fprintf(stderr, "ERROR: Failed to fetch HEAD size for %s\n", g_files[g_nfiles].url);
            return 2;
        }
        fprintf(stderr, "[http_gguf_fuse] Mounted %s (%lld bytes)\n",
                g_files[g_nfiles].name, (long long)g_files[g_nfiles].size);
        g_nfiles++;
    }

    char *fuse_argv[] = {argv[0], (char *)mnt, "-f", "-o", "ro"};
    fprintf(stderr, "[http_gguf_fuse] Entering fuse_main on %s (foreground, ro)...\n", mnt);
    fflush(stderr);
    int rc = fuse_main(5, fuse_argv, &g_ops, NULL);
    fprintf(stderr, "[http_gguf_fuse] fuse_main exited with rc=%d\n", rc);
    curl_global_cleanup();
    return rc;
}
