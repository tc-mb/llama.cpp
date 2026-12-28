// macOS-only probe for the two GGUF files used in this experiment.
// Each invocation opens a fresh read-only descriptor and mapping.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void fail(const char * what) {
    perror(what);
    exit(EXIT_FAILURE);
}

static void probe(const char * path, const char * mode) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        fail("open");
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fail("fstat");
    }
    const size_t page_size = (size_t) getpagesize();
    if (!S_ISREG(st.st_mode) || st.st_size < (off_t) (page_size * 9)) {
        fprintf(stderr, "expected regular file with at least nine pages\n");
        exit(EXIT_FAILURE);
    }
    const size_t size = (size_t) st.st_size;
    const size_t pages = (size + page_size - 1) / page_size;
    char * map = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        fail("mmap");
    }

    if (strcmp(mode, "touch") == 0) {
        // Positive control only. A separate process checks these pages.
        if (fcntl(fd, F_RDAHEAD, 0) != 0) {
            fail("F_RDAHEAD");
        }
        for (size_t i = 1; i <= 8; ++i) {
            char byte;
            if (pread(fd, &byte, 1, (off_t) (pages * i / 9 * page_size)) != 1) {
                fail("pread");
            }
        }
    } else if (strcmp(mode, "evict") == 0) {
        const size_t chunk = 128u * 1024 * 1024;
        for (size_t offset = 0; offset < size; offset += chunk) {
            const size_t len = size - offset < chunk ? size - offset : chunk;
            if (msync(map + offset, len, MS_INVALIDATE | MS_SYNC) != 0) {
                fail("msync");
            }
        }
    } else {
        size_t resident = 0;
        unsigned int samples = 0;
        char vec[8192];
        for (size_t page = 0; page < pages; page += sizeof(vec)) {
            const size_t offset = page * page_size;
            const size_t chunk = sizeof(vec) * page_size;
            const size_t len = size - offset < chunk ? size - offset : chunk;
            if (mincore(map + offset, len, vec) != 0) {
                fail("mincore");
            }
            const size_t n = (len + page_size - 1) / page_size;
            for (size_t i = 0; i < n; ++i) {
                resident += !!(vec[i] & MINCORE_INCORE);
            }
            for (size_t i = 1; i <= 8; ++i) {
                const size_t p = pages * i / 9;
                if (p >= page && p < page + n && (vec[p - page] & MINCORE_INCORE)) {
                    samples |= 1u << (i - 1);
                }
            }
        }
        printf("{\"pages\":%zu,\"resident\":%zu,\"sample_mask\":%u,\"page_size\":%zu}\n",
               pages, resident, samples, page_size);
    }

    if (munmap(map, size) != 0 || close(fd) != 0) {
        fail("unmap or close");
    }
}

int main(int argc, char ** argv) {
    if (argc != 4 || (strcmp(argv[1], "inspect") != 0 && strcmp(argv[1], "evict") != 0 &&
                      strcmp(argv[1], "touch") != 0)) {
        fprintf(stderr, "usage: cache-pages <inspect|evict|touch> standard.gguf packed.gguf\n");
        return EXIT_FAILURE;
    }
    probe(argv[2], argv[1]);
    probe(argv[3], argv[1]);
    return EXIT_SUCCESS;
}
