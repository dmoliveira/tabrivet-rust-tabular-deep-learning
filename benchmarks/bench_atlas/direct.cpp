// Optional, out-of-process XGBoost reference. No DMatrix construction or Python in the clock.
#include "c_api.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using Clock = std::chrono::steady_clock;
using std::size_t;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void xgb(int code) {
    if (code != 0) throw std::runtime_error(XGBGetLastError());
}

template <typename T>
std::vector<T> load(const std::string &path, size_t limit) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto bytes = file.tellg();
    check(bytes >= 0 && size_t(bytes) <= limit * sizeof(T) && size_t(bytes) % sizeof(T) == 0,
          "missing or invalid probe");
    std::vector<T> v(size_t(bytes) / sizeof(T));
    file.seekg(0);
    if (bytes) file.read(reinterpret_cast<char *>(v.data()), bytes);
    check(file.good(), "truncated probe");
    return v;
}

std::string array(const void *data, const std::string &shape, const char *type) {
    return "{\"version\":3,\"shape\":[" + shape + "],\"typestr\":\"<" + type +
           "\",\"data\":[" + std::to_string(reinterpret_cast<uintptr_t>(data)) + ",false]}";
}

struct Request {
    std::string values, columns, offsets;
};

int main(int argc, char **argv) try {
    check(argc == 6, "expected model, width, classes, format, version");
    int major, minor, patch;
    XGBoostVersion(&major, &minor, &patch);
    check(std::to_string(major) + "." + std::to_string(minor) + "." +
              std::to_string(patch) == argv[5], "wrong runtime");
    const size_t width = std::stoul(argv[2]), classes = std::stoul(argv[3]);
    const size_t outputs = std::max<size_t>(classes, 1);
    const bool csr = std::string(argv[4]) == "csr";
    check(width && width <= 100000 && classes <= 256, "invalid dimensions");
    auto x = load<float>("probe.f32", 64 * width);
    auto expected = load<double>(std::string(argv[1]) + "/serve.bin", 129 * outputs);
    check(expected.size() == 129 * outputs, "wrong output count");
    std::vector<uint32_t> ptr, col, pairs(128);
    if (csr) {
        ptr = load<uint32_t>("probe.ptr", 65);
        col = load<uint32_t>("probe.col", x.size());
        check(ptr.size() == 65 && ptr.front() == 0 && ptr.back() == x.size() &&
              std::is_sorted(ptr.begin(), ptr.end()) && col.size() == x.size() &&
              std::all_of(col.begin(), col.end(), [width](auto i) { return i < width; }),
              "invalid CSR");
    } else {
        check(x.size() == 64 * width, "invalid dense probe");
    }
    std::vector<Request> requests;
    for (size_t i = 0; i <= 64; ++i) {
        bool batch = i == 64;
        size_t start = batch ? 0 : i;
        if (csr) {
            size_t offset = ptr[start], n = batch ? x.size() : ptr[i+1] - offset;
            if (!batch) pairs[2*i+1] = n;
            requests.push_back({array(x.data() + offset, std::to_string(n), "f4"),
                                array(col.data() + offset, std::to_string(n), "u4"),
                                array(batch ? ptr.data() : pairs.data()+2*i, batch ? "65" : "2", "u4")});
        } else {
            auto shape = std::string(batch ? "64," : "1,") + std::to_string(width);
            requests.push_back({array(x.data() + start * width, shape, "f4"), {}, {}});
        }
    }
    BoosterHandle model = nullptr;
    xgb(XGBoosterCreate(nullptr, 0, &model));
    xgb(XGBoosterLoadModel(model, (std::string(argv[1]) + "/trees.ubj").c_str()));
    xgb(XGBoosterSetParam(model, "device", "cpu"));
    xgb(XGBoosterSetParam(model, "nthread", "1"));
    constexpr auto config = R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"missing":NaN,"strict_shape":true,"cache_id":0})";
    auto measure = [&](size_t index, size_t reference) {
        const auto &input = requests[index];
        const size_t n = index == 64 ? 64 : 1;
        bst_ulong dims = 0;
        const bst_ulong *shape = nullptr;
        const float *result = nullptr;
        auto start = Clock::now();
        if (csr) {
            xgb(XGBoosterPredictFromCSR(model, input.offsets.c_str(), input.columns.c_str(),
                input.values.c_str(), width, config, nullptr, &shape, &dims, &result));
        } else {
            xgb(XGBoosterPredictFromDense(model, input.values.c_str(), config, nullptr,
                &shape, &dims, &result));
        }
        check(dims == 2 && shape[0] == n && shape[1] == (classes == 2 ? 1 : outputs),
              "wrong result shape");
        std::vector<double> values(n * outputs);
        if (classes == 2) {
            for (size_t i = 0; i < n; ++i) {
                values[2*i] = 1.0 - result[i];
                values[2*i+1] = result[i];
            }
        } else {
            std::copy_n(result, values.size(), values.begin());
        }
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        check(ns > 0 && std::equal(values.begin(), values.end(), expected.begin() + reference * outputs),
              "clock or prediction mismatch");
        return ns;
    };
    auto first = measure(0, 0);
    auto percentiles = [&](bool batch, size_t count) {
        std::vector<int64_t> times;
        times.reserve(count);
        for (size_t i = 0; i < count + 64; ++i) {
            auto ns = batch ? measure(64, 65) : measure(i % 64, 1 + i % 64);
            if (i >= 64) times.push_back(ns);
        }
        std::sort(times.begin(), times.end());
        auto p = [&](int q) { return std::to_string(times[(count * q + 99) / 100 - 1]); };
        return "[" + p(50) + "," + p(95) + "," + p(99) + "]";
    };
    auto single = percentiles(false, 512);
    auto batch = percentiles(true, 128);
    rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "RSS unavailable");
    xgb(XGBoosterFree(model));
    auto peak = usage.ru_maxrss;
#ifndef __APPLE__
    peak *= 1024;
#endif
    std::cout << "{\"first_ns\":" << first << ",\"single_ns\":" << single << ",\"batch_ns\":"
              << batch << ",\"peak_rss_bytes\":" << peak << "}\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
