// Benchmark-only companion to tabrivet.rs. Link to the fitted estimator's C API.
#include "c_api.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Size = std::size_t;

static auto elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

static void check(int code) {
    if (code != 0) throw std::runtime_error(XGBGetLastError());
}

struct Booster {
    BoosterHandle handle{};
    Booster() { check(XGBoosterCreate(nullptr, 0, &handle)); }
    Booster(const Booster&) = delete;
    Booster& operator=(const Booster&) = delete;
    ~Booster() { XGBoosterFree(handle); }
};

static std::string array(const float* values, Size batch, Size features) {
    return R"({"data":[)" + std::to_string(reinterpret_cast<std::uintptr_t>(values)) +
           R"(,false],"shape":[)" + std::to_string(batch) + "," + std::to_string(features) +
           R"(],"typestr":"<f4","version":3})";
}

static std::vector<double> predict(BoosterHandle model, const std::string& input, Size batch,
                                   Size classes) {
    static constexpr auto config =
        R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,)"
        R"("missing":NaN,"strict_shape":true,"cache_id":0})";
    const bst_ulong* shape = nullptr;
    bst_ulong dimensions = 0;
    const float* values = nullptr;
    check(XGBoosterPredictFromDense(model, input.c_str(), config, nullptr, &shape, &dimensions,
                                    &values));
    if (dimensions != 2 || shape[0] != batch || shape[1] != (classes > 2 ? classes : 1)) {
        throw std::runtime_error("Unexpected XGBoost output shape");
    }
    // The C API returns borrowed storage. Return owned scores with the same
    // semantics as Rust, including both probabilities and the predicted class.
    if (!classes) return std::vector<double>(values, values + batch);
    std::vector<double> result;
    result.reserve(batch * (classes + 1));
    for (Size i = 0; i < batch; ++i) {
        if (classes == 2) {
            double p = values[i];
            result.push_back(p > 0.5 ? 1 : 0);
            result.push_back(1.0 - p);
            result.push_back(p);
        } else {
            const float* row = values + i * classes;
            result.push_back(std::max_element(row, row + classes) - row);
            result.insert(result.end(), row, row + classes);
        }
    }
    return result;
}

int main(int argc, char** argv) try {
    if (argc != 9) throw std::runtime_error("expected model input features rows classes batch warmup calls");
    const Size features = std::stoul(argv[3]), rows = std::stoul(argv[4]), classes = std::stoul(argv[5]);
    const Size batch = std::stoul(argv[6]), warmup = std::stoul(argv[7]), calls = std::stoul(argv[8]);
    if (!features || features > 256 || !rows || rows > 100000 ||
        !(classes == 0 || classes == 2 || classes == 3) || !batch || batch > 1024 ||
        warmup > 10000 || !calls || calls > 1000000) {
        throw std::runtime_error("Invalid benchmark dimensions");
    }

    std::ifstream file(argv[2], std::ios::binary);
    std::vector<float> values((rows + batch - 1) * features);
    if (!file.read(reinterpret_cast<char*>(values.data()), rows * features * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Incorrect input size");
    }
    for (Size i = rows * features; i < values.size(); ++i) values[i] = values[i - rows * features];
    std::vector<std::string> inputs;
    inputs.reserve(rows);
    for (Size i = 0; i < rows; ++i) inputs.push_back(array(values.data() + i * features, batch, features));

    auto start = Clock::now();
    Booster model;
    check(XGBoosterLoadModel(model.handle, argv[1]));
    check(XGBoosterSetParam(model.handle, "nthread", "1"));
    check(XGBoosterSetParam(model.handle, "device", "cpu"));
    const auto load_ns = elapsed(start);
    auto score = [&](Size offset) { return predict(model.handle, inputs[offset], batch, classes); };

    volatile double sink = 0;
    start = Clock::now();
    {
        auto reply = score(0);
        const auto first_ns = elapsed(start);
        sink = reply.front();
        std::cout << R"({"load_ns":)" << load_ns << R"(,"first_ns":)" << first_ns;
    }
    for (Size i = 0; i < warmup; ++i) sink = score(i * batch % rows).front();
    std::vector<std::int64_t> times;
    times.reserve(calls);
    auto wall = Clock::now();
    for (Size i = 0; i < calls; ++i) {
        const auto offset = i * batch % rows;
        start = Clock::now();
        auto reply = score(offset);
        times.push_back(elapsed(start));
        sink = reply.front();
    }
    const auto wall_ns = elapsed(wall);
    (void)sink;
    std::cout << R"(,"wall_ns":)" << wall_ns << R"(,"ns":[)";
    for (Size i = 0; i < calls; ++i) std::cout << (i ? "," : "") << times[i];
    std::cout << R"(],"predictions":[)" << std::setprecision(17);
    for (Size offset = 0; offset < rows; offset += batch) {
        auto reply = score(offset);
        for (Size i = 0; i < std::min(rows - offset, batch) * (classes + 1); ++i) {
            std::cout << ((offset || i) ? "," : "") << reply[i];
        }
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
