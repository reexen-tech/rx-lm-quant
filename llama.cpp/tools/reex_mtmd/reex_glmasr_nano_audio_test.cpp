#include "reex_glmasr_nano_audio.h"
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {
clip_hparams parameters() {
    clip_hparams result{};
    result.audio_sample_rate = 16000;
    result.n_mel_bins = 128;
    result.audio_n_fft = 400;
    result.audio_window_len = 400;
    result.audio_hop_len = 160;
    result.audio_chunk_len = 30;
    return result;
}

template<class T>
void write_binary(const fs::path & path, const std::vector<T> & values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
}

void require(bool condition, const std::string & description, size_t & count) {
    if (!condition) {
        throw std::runtime_error("self-test failed: " + description);
    }
    ++count;
}

int self_test() {
    size_t passed = 0;
    const size_t lengths[] = {1, 159, 160, 161, 319, 320, 321, 959, 960, 961, 1120, 1121,
                              1279, 1280, 1281, 160000, 479999, 480000, 480001, 960000, 10080000, 10080001,
                              10480000, 10560000, std::numeric_limits<size_t>::max()};
    for (size_t length : lengths) {
        const size_t retained = std::min(length, size_t(10080000));
        std::vector<reex_glmasr_nano_audio_window> windows;
        require(reex_glmasr_nano_audio_windows(length, windows), "valid layout", passed);
        require(windows.size() == (retained + 479999) / 480000, "no extra window and source cap", passed);
        size_t seen = 0;
        int64_t total_mel = 0;
        int64_t total_tokens = 0;
        for (const auto & window : windows) {
            require(window.sample_offset == seen && window.valid_samples > 0 && window.valid_samples <= 480000,
                    "window order and extent", passed);
            require(window.valid_mel == static_cast<int64_t>((window.valid_samples + 159) / 160),
                    "sample-to-mel ceil", passed);
            require(window.valid_tokens == ((window.valid_mel + 1) / 2) / 4, "conv/group ceil-floor", passed);
            seen += window.valid_samples;
            total_mel += window.valid_mel;
            total_tokens += window.valid_tokens;
        }
        require(seen == retained && total_tokens == ((total_mel + 1) / 2) / 4,
                "per-window and source aggregate token count", passed);
    }
    for (size_t length : {size_t(0)}) {
        std::vector<reex_glmasr_nano_audio_window> windows{{9, 9, 9, 9}};
        require(!reex_glmasr_nano_audio_windows(length, windows) && windows.size() == 1 && windows[0].sample_offset == 9,
                "invalid layout preserves output", passed);
    }
    require(reex_glmasr_nano_audio_token_count(-1) == -1 && reex_glmasr_nano_audio_token_count(3001) == -1 &&
            reex_glmasr_nano_audio_token_count(0) == 0 && reex_glmasr_nano_audio_token_count(6) == 0 &&
            reex_glmasr_nano_audio_token_count(7) == 1 && reex_glmasr_nano_audio_token_count(3000) == 375,
            "token boundaries", passed);

    auto hparams = parameters();
    reex_glmasr_nano_audio_preprocessor processor(hparams);
    std::vector<mtmd_audio_mel> output(1);
    output[0].n_len = 314;
    float zero = 0;
    require(!processor.preprocess(&zero, 1, output) && output[0].n_len == 314,
            "uninitialized processor rejects", passed);
    processor.initialize();
    require(!processor.preprocess(nullptr, 1, output) && output[0].n_len == 314,
            "null input rejects", passed);
    require(!processor.preprocess(&zero, 0, output) && output[0].n_len == 314,
            "empty input rejects", passed);
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        require(!processor.preprocess(&invalid, 1, output) && output[0].n_len == 314,
                "nonfinite input or overflowing computation rejects", passed);
    }
    for (size_t length : {size_t(1), size_t(961), size_t(160000), size_t(480000), size_t(480001), size_t(960000)}) {
        const std::vector<float> silence(length, 0.0f);
        require(processor.preprocess(silence.data(), silence.size(), output), "silence accepted", passed);
        std::vector<reex_glmasr_nano_audio_window> layout;
        reex_glmasr_nano_audio_windows(length, layout);
        require(output.size() == layout.size(), "silence window count", passed);
        for (size_t index = 0; index < output.size(); ++index) {
            require(output[index].n_len == 3000 && output[index].n_mel == 128 &&
                    output[index].n_len_org == layout[index].valid_mel && output[index].data.size() == 128 * 3000 &&
                    std::all_of(output[index].data.begin(), output[index].data.end(),
                                [](float value) { return value == -1.5f; }),
                    "silence floor, fixed shape and effective length", passed);
        }
    }
    std::vector<float> first(480000, 0.0f), second(1601, 0.0f);
    first[0] = 0.25f;
    first[199] = -0.5f;
    first[200] = 0.125f;
    first[479998] = -0.75f;
    first[479999] = 0.375f;
    second[0] = 1e-6f;
    second[1] = -2e-6f;
    second[1600] = 3e-6f;
    std::vector<float> combined(first);
    combined.insert(combined.end(), second.begin(), second.end());
    std::vector<mtmd_audio_mel> together, separate_first, separate_second;
    require(processor.preprocess(combined.data(), combined.size(), together) &&
            processor.preprocess(first.data(), first.size(), separate_first) &&
            processor.preprocess(second.data(), second.size(), separate_second), "boundary impulses accepted", passed);
    require(together.size() == 2 && together[0].data == separate_first[0].data &&
            together[1].data == separate_second[0].data,
            "raw-waveform split, reflection and normalization independently match each window", passed);
    require(together[0].n_len_org == 3000 && together[1].n_len_org == 11,
            "tail valid length retained", passed);
    std::vector<float> capped(10080001, 0.0f);
    capped.back() = std::numeric_limits<float>::quiet_NaN();
    require(processor.preprocess(capped.data(), capped.size(), output) && output.size() == 21 &&
            std::all_of(output.begin(), output.end(), [](const mtmd_audio_mel & mel) {
                return mel.n_len_org == 3000 && std::all_of(mel.data.begin(), mel.data.end(),
                    [](float value) { return value == -1.5f; });
            }), "oversized audio caps before discarded-tail validation", passed);

    int32_t clip_hparams::* const fields[] = {&clip_hparams::audio_sample_rate, &clip_hparams::n_mel_bins,
        &clip_hparams::audio_n_fft, &clip_hparams::audio_window_len, &clip_hparams::audio_hop_len,
        &clip_hparams::audio_chunk_len};
    for (auto field : fields) {
        auto invalid = hparams;
        ++(invalid.*field);
        bool rejected = false;
        try {
            reex_glmasr_nano_audio_preprocessor invalid_processor(invalid);
            invalid_processor.initialize();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "invalid processor contract rejects", passed);
    }
    std::cout << json({{"schema", "reex-modern-audio-preprocessor-self-test-v1"},
                      {"passed", passed}, {"failed", 0}, {"hf_numerics_validated", false}}).dump(2) << '\n';
    return 0;
}

int dump(const fs::path & source_path, const fs::path & destination, int sample_rate, int channels) {
    if (sample_rate != 16000 || channels != 1) {
        throw std::invalid_argument("raw input must already be mono float32 at 16000 Hz; this entry does not resample");
    }
    std::ifstream source(source_path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = source ? static_cast<std::streamoff>(source.tellg()) : -1;
    if (bytes < 0 || bytes % sizeof(float) != 0) {
        throw std::runtime_error("invalid float32 input byte count");
    }
    const size_t n_samples = static_cast<size_t>(bytes) / sizeof(float);
    std::vector<reex_glmasr_nano_audio_window> layout;
    if (!reex_glmasr_nano_audio_windows(n_samples, layout)) {
        throw std::runtime_error("input must contain at least one sample");
    }
    const size_t retained_samples = layout.back().sample_offset + layout.back().valid_samples;
    std::vector<float> samples(retained_samples);
    source.seekg(0);
    source.exceptions(std::ios::badbit | std::ios::failbit);
    source.read(reinterpret_cast<char *>(samples.data()), samples.size() * sizeof(float));
    auto hparams = parameters();
    reex_glmasr_nano_audio_preprocessor processor(hparams);
    processor.initialize();
    std::vector<mtmd_audio_mel> mel;
    if (!processor.preprocess(samples.data(), n_samples, mel)) {
        throw std::runtime_error("audio preprocessing rejected input");
    }
    if (!fs::create_directory(destination)) {
        throw std::runtime_error("output directory must be new");
    }
    json report = {{"schema", "reex-modern-audio-preprocessor-v1"}, {"source", fs::absolute(source_path).string()},
        {"sample_rate", sample_rate}, {"channels", channels}, {"input_dtype", "float32_le"},
        {"n_samples", n_samples}, {"original_samples", n_samples}, {"retained_samples", retained_samples},
        {"truncated_samples", n_samples - retained_samples}, {"n_fft", 400}, {"hop_length", 160}, {"n_mel", 128},
        {"window_samples", 480000}, {"center_padding", "reflect-200-after-zero-padding"},
        {"hann", "periodic-400"}, {"mel_floor", 1e-10}, {"normalization", "(max(log10_mel,window_max-8)+4)/4"},
        {"resampling", "none-prevalidated-mono-16k"}, {"empty_input", "reject"},
        {"overflow_input", "truncate-first-21-windows-with-warning"},
        {"maximum_windows", 21}, {"zero_effective_tokens", "mel-supported-runtime-skips-zero-token-window"},
        {"mel_layout", "MT"}, {"mel_dtype", "float32_le"}, {"windows", json::array()}};
    int64_t total_tokens = 0;
    for (size_t index = 0; index < mel.size(); ++index) {
        std::ostringstream label;
        label << "window-" << std::setw(2) << std::setfill('0') << index;
        const fs::path window_dir = destination / label.str();
        fs::create_directory(window_dir);
        write_binary(window_dir / "mel.f32", mel[index].data);
        std::vector<uint8_t> mask(3000, 0);
        std::fill(mask.begin(), mask.begin() + layout[index].valid_mel, uint8_t(1));
        write_binary(window_dir / "mask.u8", mask);
        std::vector<float> padded(480000, 0.0f);
        std::copy(samples.begin() + layout[index].sample_offset,
                  samples.begin() + layout[index].sample_offset + layout[index].valid_samples, padded.begin());
        write_binary(window_dir / "padded-waveform.f32", padded);
        total_tokens += layout[index].valid_tokens;
        report["windows"].push_back({{"index", index}, {"sample_offset", layout[index].sample_offset},
            {"valid_samples", layout[index].valid_samples}, {"valid_mel", layout[index].valid_mel},
            {"valid_tokens", layout[index].valid_tokens}, {"mel_shape", {128, 3000}},
            {"mel", (window_dir / "mel.f32").string()}, {"mask", (window_dir / "mask.u8").string()},
            {"padded_waveform", (window_dir / "padded-waveform.f32").string()}});
    }
    report["total_audio_tokens"] = total_tokens;
    std::ofstream manifest(destination / "meta.json");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << report.dump(2) << '\n';
    std::cout << report.dump(2) << '\n';
    return 0;
}
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--self-test")) {
            return self_test();
        }
        fs::path input, output;
        int sample_rate = 16000;
        int channels = 1;
        for (int argument = 1; argument < argc; ++argument) {
            const std::string key = argv[argument];
            if (argument + 1 >= argc) {
                throw std::invalid_argument("missing option value");
            }
            const std::string value = argv[++argument];
            if (key == "--input") {
                input = value;
            } else if (key == "--output") {
                output = value;
            } else if (key == "--sampling-rate") {
                sample_rate = std::stoi(value);
            } else if (key == "--channels") {
                channels = std::stoi(value);
            } else {
                throw std::invalid_argument("unknown option: " + key);
            }
        }
        if (input.empty() || output.empty()) {
            throw std::invalid_argument("usage: reex-glmasr-nano-audio-test --self-test | --input FLOAT32_FILE --output NEW_DIR [--sampling-rate 16000 --channels 1]");
        }
        return dump(input, fs::absolute(output), sample_rate, channels);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
