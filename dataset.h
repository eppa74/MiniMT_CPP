#pragma once
#include "zinc.h"
#include <torch/torch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

struct TokenBinDataset {
    int fd = -1;
    void* mapped = nullptr;
    size_t file_size = 0;
    size_t num_tokens = 0;
    str path;
    std::mt19937_64 rng;

    TokenBinDataset(const str& p, u64 seed = 42)
        : path(p), rng(seed) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("无法打开 tokens.bin: " + path);

        struct stat st;
        fstat(fd, &st);
        file_size = (size_t)st.st_size;

        if (file_size < sizeof(u16)) {
            close(fd);
            fd = -1;
            throw std::runtime_error("tokens.bin 为空或过小: " + path);
        }

        mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            fd = -1;
            throw std::runtime_error("mmap 失败: " + path);
        }

        num_tokens = file_size / sizeof(u16);
    }

    ~TokenBinDataset() {
        if (mapped && mapped != MAP_FAILED) munmap(mapped, file_size);
        if (fd >= 0) close(fd);
    }

    size_t size() const { return num_tokens; }

    void get_chunk(size_t start, int len, Vec<i64>& out) {
        out.resize((size_t)len + 1);
        const u16* ptr = (const u16*)mapped;
        for (int i = 0; i < len + 1; ++i) {
            size_t idx = start + (size_t)i;
            if (idx >= num_tokens) idx %= num_tokens;
            out[(size_t)i] = (i64)ptr[idx];
        }
    }

    size_t random_start(int block_size) {
        if (num_tokens <= (size_t)block_size + 2) return 0;
        std::uniform_int_distribution<size_t> dist(
            0, num_tokens - (size_t)block_size - 2
        );
        return dist(rng);
    }
};

struct SftBinDataset {
    int fd = -1;
    void* mapped = nullptr;
    size_t file_size = 0;
    int block_size = 512;
    size_t record_bytes = 0;
    size_t num_records = 0;
    str path;
    std::mt19937_64 rng;

    SftBinDataset(const str& p, int bs, u64 seed = 42)
        : path(p), block_size(bs), rng(seed) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("无法打开 sft.bin: " + path);

        struct stat st;
        fstat(fd, &st);
        file_size = (size_t)st.st_size;

        if (file_size < (size_t)block_size * 6) {
            close(fd);
            fd = -1;
            throw std::runtime_error("sft.bin 为空或过小: " + path);
        }

        mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            fd = -1;
            throw std::runtime_error("mmap 失败: " + path);
        }

        record_bytes = (size_t)block_size * (2 + 4);
        num_records = file_size / record_bytes;
    }

    ~SftBinDataset() {
        if (mapped && mapped != MAP_FAILED) munmap(mapped, file_size);
        if (fd >= 0) close(fd);
    }

    size_t size() const { return num_records; }

    bool get_record(size_t idx, Vec<i64>& x, Vec<i64>& y) {
        if (num_records == 0) return false;
        idx %= num_records;

        const u8* base = (const u8*)mapped + idx * record_bytes;
        const u16* in_ptr = (const u16*)base;
        const int32_t* lb_ptr =
            (const int32_t*)(base + (size_t)block_size * 2);

        x.resize((size_t)block_size);
        y.resize((size_t)block_size);

        int valid = 0;
        for (int i = 0; i < block_size; ++i) {
            x[(size_t)i] = (i64)in_ptr[i];
            y[(size_t)i] = (i64)lb_ptr[i];
            if (y[(size_t)i] >= 0) valid++;
        }
        return valid > 0;
    }
};

inline torch::Tensor masked_cross_entropy(torch::Tensor logits,
                                          torch::Tensor targets) {
    int V = (int)logits.size(-1);
    auto logits_flat = logits.reshape({-1, V});
    auto targets_flat = targets.reshape({-1});

    auto log_probs = torch::log_softmax(logits_flat, -1);
    auto valid = targets_flat != -100;
    auto safe_targets =
        torch::where(valid, targets_flat, torch::zeros_like(targets_flat));

    auto nll =
        -log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1);
    auto denom = valid.sum().clamp_min(1).to(nll.dtype());
    return (nll * valid.to(nll.dtype())).sum() / denom;
}