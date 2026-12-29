#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../mtmd/mtmd-audio.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct reex_glmasr_nano_audio_window {
    size_t sample_offset;
    size_t valid_samples;
    int64_t valid_mel;
    int64_t valid_tokens;
};

// The source processor retains at most floor(655 / 30) complete windows.
// The native adapter retains these windows and explicitly warns when truncating.
constexpr size_t REEX_GLMASR_AUDIO_WINDOW_SAMPLES = 480000;
constexpr size_t REEX_GLMASR_AUDIO_MAX_WINDOWS = 21;
constexpr int64_t REEX_GLMASR_AUDIO_MEL_FRAMES = 3000;

int64_t reex_glmasr_nano_audio_token_count(int64_t valid_mel);
bool reex_glmasr_nano_audio_windows(size_t n_samples, std::vector<reex_glmasr_nano_audio_window> & windows);

struct reex_glmasr_nano_audio_preprocessor : mtmd_audio_preprocessor {
    explicit reex_glmasr_nano_audio_preprocessor(const mtmd_model * model) : mtmd_audio_preprocessor(model) {}
    explicit reex_glmasr_nano_audio_preprocessor(const mtmd_hparams & hparams) : mtmd_audio_preprocessor(hparams, nullptr) {}

    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) const;
    bool process(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output, bool) const override {
        return preprocess(samples, n_samples, output);
    }

  private:
    mtmd_audio_cache cache;
    bool initialized = false;
};

#endif
