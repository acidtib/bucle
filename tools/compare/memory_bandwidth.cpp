// Build with c++ -O3 -march=native -std=c++20 -pthread.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

struct Range {
    size_t offset;
    size_t length;
};

static uint64_t read_range(const char * data, Range range) {
    uint64_t sum = 0;
    const char * begin = data + range.offset;
    // memcpy lets the compiler vectorize without assuming tensor alignment.
    for (size_t offset = 0; offset < range.length; offset += sizeof(uint64_t)) {
        uint64_t value;
        std::memcpy(&value, begin + offset, sizeof(value));
        sum += value;
    }
    return sum;
}

static void measure(const char * data, const std::vector<Range> & ranges, const char * label) {
    constexpr int repeats = 3;
    size_t bytes = 0;
    for (auto range : ranges) {
        bytes += range.length;
    }
    for (int threads = 1; threads <= 8; ++threads) {
        std::barrier start(threads + 1);
        std::barrier finish(threads + 1);
        std::atomic<uint64_t> checksum = 0;
        std::vector<std::jthread> workers;
        for (int thread = 0; thread < threads; ++thread) {
            workers.emplace_back([&, thread] {
                for (int repeat = 0; repeat <= repeats; ++repeat) {
                    start.arrive_and_wait();
                    uint64_t sum = 0;
                    for (size_t index = thread; index < ranges.size(); index += threads) {
                        sum += read_range(data, ranges.at(index));
                    }
                    checksum.fetch_add(sum, std::memory_order_relaxed);
                    finish.arrive_and_wait();
                }
            });
        }
        // Warm the file cache and finish any first-touch faults before timing.
        start.arrive_and_wait();
        finish.arrive_and_wait();
        const auto begin = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < repeats; ++repeat) {
            start.arrive_and_wait();
            finish.arrive_and_wait();
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::cout << label << '\t' << threads << '\t' << std::fixed << std::setprecision(2)
                  << bytes * repeats / seconds / 1e9 << '\t' << checksum.load() << '\n';
    }
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "usage: memory_bandwidth MODEL [SAMPLE_MIB, 0 for all] < expert-ranges.tsv\n";
        return 2;
    }
    // Use the same number of bytes and read size for both mappings.
    constexpr size_t block = 8 * 1024 * 1024;
    std::vector<Range> all_ranges;
    std::vector<Range> mapped_ranges;
    std::vector<Range> huge_ranges;
    size_t offset, length, extent = 0;
    while (std::cin >> offset >> length) {
        while (length >= block) {
            all_ranges.push_back({offset, block});
            offset += block;
            length -= block;
        }
    }
    if (all_ranges.empty()) {
        throw std::runtime_error("no expert ranges");
    }
    const size_t limit_mib = argc == 3 ? std::stoull(argv[2]) : 2048;
    const size_t samples = limit_mib == 0 ? all_ranges.size()
        : std::min(all_ranges.size(), limit_mib / (block >> 20));
    if (samples == 0) {
        throw std::runtime_error("sample is smaller than one 8 MiB block");
    }
    for (size_t index = 0; index < samples; ++index) {
        auto range = all_ranges.at(index * all_ranges.size() / samples);
        mapped_ranges.push_back(range);
        huge_ranges.push_back({index * block, block});
        extent = std::max(extent, range.offset + range.length);
    }
    const int fd = open(argv[1], O_RDONLY);
    if (fd == -1) {
        throw std::runtime_error("could not open model");
    }
    const auto * mapped = static_cast<const char *>(mmap(nullptr, extent, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("could not map model");
    }
    std::cout << "mapping\tthreads\tGB/s\tchecksum\n";
    measure(mapped, mapped_ranges, "GGUF");
    if (munmap(const_cast<char *>(mapped), extent) != 0) {
        throw std::runtime_error("could not unmap model");
    }

    const size_t bytes = huge_ranges.size() * block;
    auto * huge = static_cast<char *>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (huge == MAP_FAILED || madvise(huge, bytes, MADV_HUGEPAGE) != 0) {
        throw std::runtime_error("could not prepare anonymous THP mapping");
    }
    std::memset(huge, 1, bytes);
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool in_mapping = false;
    while (std::getline(smaps, line)) {
        if (!line.empty() && std::isxdigit(static_cast<unsigned char>(line.front())) && line.find('-') != std::string::npos) {
            in_mapping = std::stoull(line, nullptr, 16) == reinterpret_cast<uintptr_t>(huge);
        }
        if (in_mapping && line.starts_with("AnonHugePages:")) {
            std::cerr << line << '\n';
            break;
        }
    }
    measure(huge, huge_ranges, "anonymous THP");
    if (munmap(huge, bytes) != 0) {
        throw std::runtime_error("could not unmap anonymous buffer");
    }
}
