#include "reex_glmasr_nano_audio.h"

#ifdef REEX_AUDIO_ADAPTERS

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
constexpr int N_FFT = 400;
constexpr int N_MEL = 128;
constexpr int HOP = 160;
constexpr int PAD = N_FFT / 2;
constexpr int N_WORKERS = 4;

void mel_frames(const mtmd_audio_cache & cache, const std::vector<float> & padded, int worker, mtmd_audio_mel & mel) {
    std::array<float, N_MEL> frame{};
    for (int64_t index = worker; index < mel.n_len; index += N_WORKERS) {
        const float * samples = padded.data() + index * HOP;
        if (std::all_of(samples, samples + N_FFT, [](float sample) { return sample == 0.0f; })) {
            frame.fill(-10.0f);
        } else {
            mtmd_audio_log_mel_frame(cache, samples, N_FFT, N_MEL, frame.data());
        }
        for (int mel_index = 0; mel_index < N_MEL; ++mel_index) {
            mel.data[static_cast<size_t>(mel_index) * mel.n_len + index] = frame[mel_index];
        }
    }
}
}

int64_t reex_glmasr_nano_audio_token_count(int64_t valid_mel) {
    if (valid_mel < 0 || valid_mel > REEX_GLMASR_AUDIO_MEL_FRAMES) {
        return -1;
    }
    return ((valid_mel + 1) / 2) / 4;
}

bool reex_glmasr_nano_audio_windows(size_t n_samples, std::vector<reex_glmasr_nano_audio_window> & windows) {
    if (n_samples == 0) {
        return false;
    }
    n_samples = std::min(n_samples, REEX_GLMASR_AUDIO_WINDOW_SAMPLES * REEX_GLMASR_AUDIO_MAX_WINDOWS);
    std::vector<reex_glmasr_nano_audio_window> result;
    const size_t count = (n_samples + REEX_GLMASR_AUDIO_WINDOW_SAMPLES - 1) / REEX_GLMASR_AUDIO_WINDOW_SAMPLES;
    result.reserve(count);
    for (size_t index = 0; index < count; ++index) {
        const size_t offset = index * REEX_GLMASR_AUDIO_WINDOW_SAMPLES;
        const size_t valid = std::min(REEX_GLMASR_AUDIO_WINDOW_SAMPLES, n_samples - offset);
        const int64_t valid_mel = static_cast<int64_t>((valid + HOP - 1) / HOP);
        result.push_back({offset, valid, valid_mel, reex_glmasr_nano_audio_token_count(valid_mel)});
    }
    windows = std::move(result);
    return true;
}

void reex_glmasr_nano_audio_preprocessor::initialize() {
    initialized = false;
    if (hparams.audio_sample_rate != 16000 || hparams.n_mel_bins != N_MEL || hparams.audio_n_fft != N_FFT ||
        hparams.audio_window_len != N_FFT || hparams.audio_hop_len != HOP || hparams.audio_chunk_len != 30) {
        throw std::invalid_argument("modern audio preprocessing requires mono 16 kHz, 128 mel, FFT/window 400, hop 160, 30 s");
    }
    cache.fill_sin_cos_table(N_FFT);
    cache.fill_hann_window(N_FFT, true);
    cache.fill_mel_filterbank_matrix(N_MEL, N_FFT, 16000);
    initialized = true;
}

bool reex_glmasr_nano_audio_preprocessor::preprocess(const float * samples, size_t n_samples,
                                                    std::vector<mtmd_audio_mel> & output) const {
    std::vector<reex_glmasr_nano_audio_window> windows;
    if (!initialized || samples == nullptr || !reex_glmasr_nano_audio_windows(n_samples, windows)) {
        return false;
    }
    const size_t retained = windows.back().sample_offset + windows.back().valid_samples;
    if (retained < n_samples) {
        LOG_WRN("%s: truncating original_samples=%zu to retained_samples=%zu (21 windows / 630 s)\n",
                __func__, n_samples, retained);
    }
    if (!std::all_of(samples, samples + retained, [](float value) { return std::isfinite(value); })) {
        return false;
    }
    std::vector<mtmd_audio_mel> result;
    result.reserve(windows.size());
    for (const auto & window : windows) {
        // Reflect the fixed, zero-padded window rather than the original valid-length waveform.
        std::vector<float> padded(REEX_GLMASR_AUDIO_WINDOW_SAMPLES + 2 * PAD, 0.0f);
        std::copy(samples + window.sample_offset, samples + window.sample_offset + window.valid_samples,
                  padded.begin() + PAD);
        for (int index = 0; index < PAD; ++index) {
            padded[index] = padded[2 * PAD - index];
            padded[PAD + REEX_GLMASR_AUDIO_WINDOW_SAMPLES + index] =
                padded[PAD + REEX_GLMASR_AUDIO_WINDOW_SAMPLES - 2 - index];
        }
        mtmd_audio_mel mel;
        mel.n_mel = N_MEL;
        mel.n_len = REEX_GLMASR_AUDIO_MEL_FRAMES;
        // This modern preprocessor uses n_len_org for valid mel frames, not raw samples.
        mel.n_len_org = window.valid_mel;
        mel.data.resize(static_cast<size_t>(mel.n_mel) * mel.n_len);
        std::array<std::thread, N_WORKERS - 1> workers;
        for (int worker = 1; worker < N_WORKERS; ++worker) {
            workers[worker - 1] = std::thread(mel_frames, std::cref(cache), std::cref(padded), worker, std::ref(mel));
        }
        mel_frames(cache, padded, 0, mel);
        for (auto & worker : workers) {
            worker.join();
        }
        if (!std::all_of(mel.data.begin(), mel.data.end(), [](float value) { return std::isfinite(value); })) {
            return false;
        }
        const float floor = *std::max_element(mel.data.begin(), mel.data.end()) - 8.0f;
        for (float & value : mel.data) {
            value = (std::max(value, floor) + 4.0f) / 4.0f;
        }
        result.push_back(std::move(mel));
    }
    output = std::move(result);
    return true;
}

#endif
