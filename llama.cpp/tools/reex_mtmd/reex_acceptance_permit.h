#pragma once

#include "../../vendor/nlohmann/json.hpp"

#include <filesystem>
#include <string>

// The permit check is metadata-only; backend initialization is an explicit separate step.
nlohmann::ordered_json reex_acceptance_validate_permit(
    const std::filesystem::path & permit_path,
    const std::filesystem::path & selection_path,
    const nlohmann::ordered_json & selection,
    const std::filesystem::path & text_model,
    const std::filesystem::path & audio_model,
    const nlohmann::ordered_json & actual_config,
    bool check_only);

// Formal execution uses linked backends only and rechecks their closure before model loading.
nlohmann::ordered_json reex_acceptance_initialize_backends(
    const std::filesystem::path & permit_path,
    const std::string & expected_permit_sha256);

nlohmann::ordered_json reex_acceptance_recheck_backends(
    const std::filesystem::path & permit_path,
    const std::string & expected_permit_sha256);
