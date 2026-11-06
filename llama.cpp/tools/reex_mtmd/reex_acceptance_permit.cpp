#include "reex_acceptance_permit.h"

#include "hash/hash.h"
#include "ggml-backend.h"
#include "llama.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

void require(bool value, const std::string & message) {
    if (!value) { throw std::runtime_error("acceptance permit: " + message); }
}

void nonempty(const json & value, const std::string & field) {
    require(value.is_string() && !value.get<std::string>().empty(), field + " requires a nonempty string");
}

bool exact(const json & left, const json & right) {
    // JSON has one integer kind; nlohmann distinguishes parsed unsigned and C++ signed storage.
    if (left.is_number_integer() && right.is_number_integer()) {
        if (!left.is_number_unsigned() && left.get<int64_t>() < 0) {
            return !right.is_number_unsigned() && left.get<int64_t>() == right.get<int64_t>();
        }
        if (!right.is_number_unsigned() && right.get<int64_t>() < 0) { return false; }
        return left.get<uint64_t>() == right.get<uint64_t>();
    }
    if (left.type() != right.type()) { return false; }
    if (left.is_array()) {
        if (left.size() != right.size()) { return false; }
        for (size_t index = 0; index < left.size(); ++index) {
            if (!exact(left[index], right[index])) { return false; }
        }
        return true;
    }
    if (left.is_object()) {
        if (left.size() != right.size()) { return false; }
        for (const auto & item : left.items()) {
            if (!right.contains(item.key()) || !exact(item.value(), right.at(item.key()))) { return false; }
        }
        return true;
    }
    return left == right;
}

void digest(const json & value, const std::string & name) {
    require(value.is_string(), name + " requires a SHA256 string");
    const auto text = value.get<std::string>();
    require(text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos,
        name + " has an invalid SHA256");
}

fs::path canonical(const json & value) {
    nonempty(value, "path");
    const fs::path path(value.get<std::string>());
    require(path.is_absolute(), "frozen references require absolute paths");
    require(fs::is_regular_file(path), "reference is not a regular file: " + path.string());
    return fs::canonical(path);
}

std::string file_sha(const fs::path & path) {
    std::ifstream stream(path, std::ios::binary);
    require(static_cast<bool>(stream), "cannot read reference: " + path.string());
    sha256_t state;
    sha256_init(&state);
    std::array<unsigned char, 1024 * 1024> block {};
    while (stream) {
        stream.read(reinterpret_cast<char *>(block.data()), block.size());
        sha256_update(&state, block.data(), static_cast<size_t>(stream.gcount()));
    }
    require(stream.eof(), "reference read failed: " + path.string());
    unsigned char bytes[SHA256_DIGEST_SIZE];
    sha256_final(&state, bytes);
    static const char hex[] = "0123456789abcdef";
    std::string result;
    for (const auto byte : bytes) { result += hex[byte >> 4]; result += hex[byte & 15]; }
    return result;
}

fs::path reference(const json & value) {
    require(value.is_object(), "file reference must be an object");
    digest(value.at("sha256"), "file reference");
    const fs::path path = canonical(value.at("path"));
    require(file_sha(path) == value.at("sha256").get<std::string>(), "SHA256 mismatch: " + path.string());
    if (value.contains("bytes")) {
        require(value.at("bytes").is_number_unsigned() && value.at("bytes").get<uint64_t>() == fs::file_size(path),
            "byte-size identity differs: " + path.string());
    }
    return path;
}

json read_json(const fs::path & path) {
    require(fs::file_size(path) <= 64 * 1024 * 1024, "JSON reference exceeds size limit");
    std::ifstream stream(path);
    require(static_cast<bool>(stream), "cannot read JSON reference");
    return json::parse(stream);
}

json json_reference(const json & value) { return read_json(reference(value)); }

void true_field(const json & record, const std::string & field) {
    require(record.at(field).is_boolean() && record.at(field).get<bool>(), "missing explicit " + field);
}

void review(const json & value, const std::string & actor, const std::string & decision) {
    require(value.at("status") == "confirmed" && value.at("reviewer") == actor && value.at("decision") == decision,
        "required human review/decision is unresolved or differs");
    nonempty(value.at("timestamp_utc"), "review timestamp");
    nonempty(value.at("reason"), "review reason");
}

void check_decisions(const json & approval, const json & confirmation, const json & bundle) {
    const auto & payload = approval.at("decision_payload");
    digest(approval.at("decision_payload_sha256"), "decision_payload_sha256");
    nonempty(approval.at("decision_payload_canonical_json"), "decision_payload_canonical_json");
    const auto text = approval.at("decision_payload_canonical_json").get<std::string>();
    require(hash_sha256_hex(text.data(), text.size()) == approval.at("decision_payload_sha256") &&
        exact(json::parse(text), payload), "decision payload serialization/SHA differs");
    require(exact(approval.at("decision_payload_sha256"), confirmation.at("decision_payload_sha256")),
        "confirmed decision payload SHA differs");
    const auto source_text = confirmation.at("source").at("text").get<std::string>();
    require(source_text.find(approval.at("bundle_sha256").get<std::string>()) != std::string::npos &&
        source_text.find(approval.at("decision_payload_sha256").get<std::string>()) != std::string::npos,
        "confirmation source does not name the exact bundle and decision payload");
    require(exact(payload.at("run_scope"), confirmation.at("scope")), "decision run scope differs");
    const auto independent = json_reference(payload.at("independent_review"));
    require(independent.at("schema") == "glmasr-acceptance-independent-review-v1" &&
        independent.at("status") == "accepted_for_exact_candidate" &&
        exact(independent.at("bundle_sha256"), approval.at("bundle_sha256")) &&
        exact(independent.at("test_fixture"), approval.at("test_fixture")) &&
        independent.at("unresolved_blockers").is_array() && independent.at("unresolved_blockers").empty(),
        "necessary independent review is unresolved or refers to a different candidate");
    nonempty(independent.at("reviewer"), "independent reviewer");
    nonempty(independent.at("timestamp_utc"), "independent review timestamp");
    reference(independent.at("source_report"));
    const auto & assets = bundle.at("assets");
    for (const auto * name : {"policy", "annotations", "dev_observations", "cards_index"}) { reference(assets.at(name)); }
    require(exact(payload.at("policy_sha256"), assets.at("policy").at("sha256")) &&
        exact(payload.at("annotations_sha256"), assets.at("annotations").at("sha256")),
        "decision policy/annotations identity differs");
    const auto actor = confirmation.at("actor").get<std::string>();
    review(payload.at("policy_review"), actor, "approve_exact_reference_policy");
    review(payload.at("annotation_review"), actor, "approve_exact_reference_annotations");
    const auto & budget = payload.at("quality_budget");
    require(budget.at("unit") == "absolute_percentage_points", "budget unit must be absolute_percentage_points");
    const auto & limits = budget.at("limits");
    require(limits.is_object() && limits.size() == 2, "budget requires both native groups");
    for (const auto * group : {"structure", "product"}) {
        const auto & language_limits = limits.at(group);
        require(language_limits.is_object() && language_limits.size() == 2, "budget requires both languages");
        for (const auto * language : {"zh", "en"}) {
            const auto & limit = language_limits.at(language);
            require(limit.is_number() && !limit.is_boolean() && std::isfinite(limit.get<double>()) && limit.get<double>() >= 0,
                "budget limit requires a finite nonnegative number");
        }
    }
    const auto & coverage = payload.at("coverage");
    require(coverage.is_object() && coverage.size() == 5, "coverage requires all five fixed conditions");
    for (const auto * name : {"missing", "execution_errors", "input_truncated", "output_truncated", "empty_hypotheses"}) {
        require(coverage.at(name).is_number_unsigned() && coverage.at(name) == 0, "coverage requires integer zero: " + std::string(name));
    }
    const auto observations = json_reference(assets.at("dev_observations"));
    require(observations.is_array() && observations.size() == 4, "dev observations require all four group/language rows");
    std::set<std::pair<std::string, std::string>> observed;
    for (const auto & row : observations) {
        const auto group = row.at("group").get<std::string>();
        const auto language = row.at("language").get<std::string>();
        require((group == "structure" || group == "product") && (language == "zh" || language == "en") &&
            observed.emplace(group, language).second, "duplicate/invalid dev observation");
        for (const auto * name : {"reference_units", "hf_errors", "native_errors"}) {
            require(row.at(name).is_number_unsigned(), "dev counts require nonnegative integers");
        }
        const long double units = row.at("reference_units").get<uint64_t>();
        const long double hf = row.at("hf_errors").get<uint64_t>();
        const long double native = row.at("native_errors").get<uint64_t>();
        require(units > 0 && 100 * (native - hf) <= limits.at(group).at(language).get<long double>() * units,
            "known dev observations do not satisfy the selected aggregate budget");
    }
    require(payload.at("known_dev_risk_mode") == "explicit_per_card_known_dev_risk",
        "strict zero-new-critical policy is not satisfied by the known dev errors");
    const auto index = json_reference(assets.at("cards_index"));
    const auto & indexed = index.at("cards");
    require(indexed.is_array() && indexed.size() == 4, "known dev cards index requires all four cards");
    std::map<std::string, std::string> indexed_cards;
    std::set<std::pair<std::string, std::string>> indexed_occurrences;
    for (const auto & card : indexed) {
        const auto id = card.at("card_id").get<std::string>();
        const auto group = card.at("group").get<std::string>();
        const auto sample = card.at("sample_id").get<std::string>();
        require((group == "structure" || group == "product") &&
            (sample == "2035-147960-0002" || sample == "2035-147960-0015") &&
            indexed_occurrences.emplace(group, sample).second, "known dev card group/sample identity differs");
        digest(card.at("annotation_sha256"), "card annotation SHA");
        reference(card.at("card"));
        require(indexed_cards.emplace(id, card.at("card").at("sha256").get<std::string>()).second,
            "duplicate known dev card index");
    }
    const auto & cards = payload.at("known_dev_cards");
    require(cards.is_array() && cards.size() == 4, "four known dev fact/risk decisions are required");
    std::set<std::string> decisions;
    for (const auto & card : cards) {
        const auto id = card.at("card_id").get<std::string>();
        require(decisions.insert(id).second && indexed_cards.count(id) == 1 &&
            card.at("card_sha256") == indexed_cards.at(id), "known dev card identity differs");
        review(card.at("fact"), actor, "introduced_span_error");
        review(card.at("risk"), actor, "accept_limited_known_dev_risk");
    }
}

void check_selection(const json & selection, const fs::path & root, bool fixture) {
    require(selection.at("mode") == "holdout-locked", "formal selection must retain holdout-locked mode");
    const auto & samples = selection.at("samples");
    require(samples.is_array() && samples.size() == 200, "formal selection requires all 200 holdout samples");
    std::set<std::string> ids;
    std::map<std::string, size_t> counts;
    for (const auto & sample : samples) {
        const auto id = sample.at("id").get<std::string>();
        require(!id.empty() && id != "." && id != ".." &&
            id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") == std::string::npos,
            "sample ID is not filesystem-safe ASCII");
        require(ids.insert(id).second, "duplicate sample ID: " + id);
        require(sample.at("split") == "holdout", "sample is not holdout: " + id);
        if (sample.contains("holdout")) { true_field(sample, "holdout"); }
        const auto language = sample.at("language").get<std::string>();
        require(language == "zh" || language == "en", "invalid language: " + id);
        require(sample.at("label_source") == "human", "reference must remain human: " + id);
        require(sample.at("reference").is_string(), "reference text is missing: " + id);
        require(sample.at("sampling_rate").is_number_integer() && sample.at("sampling_rate") == 16000 &&
            sample.at("channels").is_number_integer() && sample.at("channels") == 1 &&
            sample.at("samples").is_number_unsigned() && sample.at("samples").get<size_t>() > 0,
            "invalid mono16k sample identity: " + id);
        const auto & identity = sample.at("data_identity");
        if (identity.contains("split")) { require(identity.at("split") == "holdout", "serialized split identity differs: " + id); }
        if (identity.contains("holdout")) { true_field(identity, "holdout"); }
        digest(identity.at("manifest_sha256"), "manifest_sha256");
        const auto & frozen = identity.at("sample");
        if (frozen.contains("holdout")) { true_field(frozen, "holdout"); }
        for (const auto * field : {"id", "language", "split", "label_source", "reference", "audio_sha256",
                "sampling_rate", "channels", "samples"}) {
            require(exact(sample.at(field), frozen.at(field)), "nested frozen identity differs at " + std::string(field) + ": " + id);
        }
        require(frozen.at("order").is_number_unsigned() && frozen.at("order").get<size_t>() == counts[language]++,
            "split-local order differs: " + id);
        const auto & source = frozen.at("source");
        for (const auto * field : {"dataset", "revision", "path"}) { nonempty(source.at(field), field); }
        require(source.at("official_split") == (language == "zh" ? "test" : "test-clean"),
            "official holdout split differs: " + id);
        const auto & pcm = frozen.at("canonical_pcm");
        for (const auto * field : {"sampling_rate", "channels", "samples"}) {
            require(exact(sample.at(field), pcm.at(field)), "canonical PCM identity differs: " + id);
        }
        require(exact(sample.at("pcm_sha256"), pcm.at("sha256")) &&
            exact(sample.at("pcm_sha256"), frozen.at("decoded_pcm_f32le_sha256")) && pcm.at("encoding") == "float32-le",
            "nested PCM SHA/encoding differs: " + id);
        for (const auto * prefix : {"audio", "pcm"}) {
            const bool audio = std::string(prefix) == "audio";
            const auto name = audio ? "audio_file" : "pcm_f32";
            fs::path path(sample.at(name).get<std::string>());
            if (!path.is_absolute()) { path = root / path; }
            const auto target = reference({{"path", fs::absolute(path).string()},
                {"sha256", sample.at(audio ? "audio_sha256" : "pcm_sha256")}});
            if (!audio) {
                require(fs::file_size(target) == sample.at("samples").get<size_t>() * sizeof(float),
                    "canonical PCM byte length differs: " + id);
            }
        }
        // Synthetic fixtures are checked in a dedicated no-loading mode and cannot authorize execution.
        if (fixture) { require(sample.value("test_fixture", false), "fixture sample lacks explicit fixture identity"); }
    }
    require(counts["zh"] == 100 && counts["en"] == 100, "formal selection requires zh100/en100");
}

void check_artifacts(const json & values) {
    require(values.is_array() && !values.empty(), "source/build/runtime artifact references are required");
    std::map<std::string, size_t> roles;
    std::set<fs::path> paths, libraries;
    bool current_binary = false;
    const auto executable = fs::canonical("/proc/self/exe");
    for (const auto & artifact : values) {
        const auto path = reference(artifact);
        require(paths.insert(path).second, "duplicate artifact reference");
        const auto role = artifact.at("role").get<std::string>();
        ++roles[role];
        if (role == "binary" && path == executable) { current_binary = true; }
        if (role == "library") { libraries.insert(path); }
    }
    for (const auto * role : {"source", "build", "binary", "library"}) {
        require(roles[role] > 0, "missing artifact role: " + std::string(role));
    }
    require(current_binary, "running executable is absent from approved binary artifacts");
    std::ifstream maps("/proc/self/maps");
    require(static_cast<bool>(maps), "cannot inspect loaded project libraries");
    std::set<fs::path> loaded;
    for (std::string line; std::getline(maps, line);) {
        const auto begin = line.find('/');
        if (begin == std::string::npos) { continue; }
        const fs::path path(line.substr(begin));
        const auto name = path.filename().string();
        if (name.rfind("libllama", 0) == 0 || name.rfind("libmtmd", 0) == 0 || name.rfind("libggml", 0) == 0) {
            require(fs::is_regular_file(path), "loaded project library is unavailable or deleted");
            const auto resolved = fs::canonical(path);
            require(libraries.count(resolved) == 1, "loaded project library is absent from approved artifacts: " + resolved.string());
            loaded.insert(resolved);
        }
    }
    require(!loaded.empty(), "no approved project runtime library was observed");
}

void check_backend_loading(const json & policy, const json & artifacts) {
    require(policy.at("mode") == "linked_only_no_dynamic_search", "formal backend loading mode differs");
    require(exact(policy.at("environment"), {{"GGML_BACKEND_PATH", nullptr}}),
        "backend environment contract differs");
    require(std::getenv("GGML_BACKEND_PATH") == nullptr,
        "GGML_BACKEND_PATH must be unset before formal backend initialization");
    require(exact(policy.at("linked_backends"), json::array({"CUDA", "CPU"})),
        "linked backend contract differs");
    nonempty(policy.at("runtime_directory"), "runtime_directory");
    const fs::path directory(policy.at("runtime_directory").get<std::string>());
    require(directory.is_absolute() && fs::is_directory(directory) && fs::canonical(directory) == directory,
        "formal runtime directory must be an absolute canonical directory");
    std::map<fs::path, json> approved;
    for (const auto & artifact : artifacts) {
        const auto role = artifact.at("role").get<std::string>();
        if (role != "binary" && role != "library") { continue; }
        const auto path = canonical(artifact.at("path"));
        approved.emplace(path, json {{"path", artifact.at("path")}, {"sha256", artifact.at("sha256")},
            {"bytes", artifact.at("bytes")}, {"role", role}});
    }
    const auto & files = policy.at("runtime_files");
    require(files.is_array() && files.size() == approved.size() && !files.empty(),
        "formal runtime files must match all binary/library artifacts");
    std::set<fs::path> frozen;
    fs::path previous;
    for (const auto & file : files) {
        const auto path = reference(file);
        require(path.parent_path() == directory && !fs::is_symlink(fs::path(file.at("path").get<std::string>())) &&
            path.string() == file.at("path").get<std::string>(), "formal runtime file escapes canonical directory");
        require((previous.empty() || previous < path) && frozen.insert(path).second,
            "formal runtime files must be unique and sorted by path");
        previous = path;
        require(approved.count(path) == 1 && exact(file, approved.at(path)),
            "formal runtime file differs from approved binary/library artifact");
    }
    std::set<fs::path> actual;
    for (const auto & entry : fs::directory_iterator(directory)) {
        require(entry.is_regular_file() && !entry.is_symlink(), "unexpected non-regular formal runtime entry");
        actual.insert(entry.path());
    }
    require(actual == frozen, "formal runtime directory contains missing or extra files");
    require(fs::canonical("/proc/self/exe").parent_path() == directory,
        "formal executable is outside frozen runtime directory");
}

json backend_names() {
    json names = json::array();
    for (size_t index = 0; index < ggml_backend_reg_count(); ++index) {
        names.push_back(ggml_backend_reg_name(ggml_backend_reg_get(index)));
    }
    return names;
}

json current_backend_permit(const fs::path & path, const std::string & expected_sha) {
    require(file_sha(path) == expected_sha, "permit changed after initial validation");
    const auto permit = read_json(path);
    check_artifacts(permit.at("artifacts"));
    check_backend_loading(permit.at("backend_loading"), permit.at("artifacts"));
    return permit;
}

} // namespace

json reex_acceptance_validate_permit(const fs::path & permit_path, const fs::path & selection_path,
        const json & selection, const fs::path & text_model, const fs::path & audio_model,
        const json & actual_config, bool check_only) {
    const json permit = read_json(permit_path);
    require(permit.at("schema") == "reex.glmasr.acceptance.native-permit.v1" &&
        permit.at("purpose") == "formal_holdout", "incorrect permit schema/purpose");
    require(permit.at("test_fixture").is_boolean(), "test_fixture must be a boolean");
    const bool fixture = permit.at("test_fixture").get<bool>();
    require(!fixture || check_only, "synthetic permit cannot authorize model execution");
    const auto group = permit.at("group").get<std::string>();
    require(group == "structure" || group == "product", "invalid native group");
    require(exact(permit.at("effective_config"), actual_config), "actual effective configuration differs");
    require(actual_config.at("group") == group, "actual group differs");
    require(reference(permit.at("selection")) == fs::canonical(selection_path), "actual selection path differs");
    require(reference(permit.at("models").at("text")) == fs::canonical(text_model), "actual text model differs");
    require(reference(permit.at("models").at("audio")) == fs::canonical(audio_model), "actual audio model differs");
    const auto bundle = json_reference(permit.at("bundle"));
    const auto & binding = bundle.at("native_bindings").at(group);
    for (const auto * field : {"selection", "models", "effective_config", "artifacts", "backend_loading"}) {
        require(exact(binding.at(field), permit.at(field)), "approved bundle binding differs at " + std::string(field));
    }
    const auto approval = json_reference(permit.at("approval_record"));
    const auto confirmation = json_reference(permit.at("confirmation_record"));
    require(approval.at("schema") == "glmasr-acceptance-decisions-v1", "incorrect approval schema");
    for (const auto * field : {"approved", "formal_gate_enabled", "holdout_authorized"}) { true_field(approval, field); }
    require(exact(approval.at("bundle_sha256"), permit.at("bundle").at("sha256")), "approval bundle SHA differs");
    digest(permit.at("confirmation_sha256_expected"), "confirmation_sha256_expected");
    require(exact(approval.at("confirmation_sha256"), permit.at("confirmation_record").at("sha256")) &&
        exact(permit.at("confirmation_sha256_expected"), permit.at("confirmation_record").at("sha256")),
        "explicit confirmation SHA chain differs");
    require(confirmation.at("schema") == "glmasr-human-confirmation-v1" &&
        confirmation.at("decision") == "authorize_exact_formal_holdout", "explicit run confirmation is missing");
    nonempty(confirmation.at("actor"), "confirmation actor");
    nonempty(confirmation.at("timestamp_utc"), "confirmation timestamp");
    require(exact(confirmation.at("bundle_sha256"), permit.at("bundle").at("sha256")), "confirmation bundle SHA differs");
    require(confirmation.at("test_fixture").is_boolean() && confirmation.at("test_fixture").get<bool>() == fixture &&
        approval.at("test_fixture").is_boolean() && approval.at("test_fixture").get<bool>() == fixture,
        "confirmation/approval fixture identity differs");
    const auto & source = confirmation.at("source");
    require(source.at("kind") == "user_message", "confirmation must bind the actual user-message source");
    nonempty(source.at("id"), "confirmation source ID");
    nonempty(source.at("text"), "confirmation source text");
    digest(source.at("sha256"), "confirmation source SHA");
    const auto source_text = source.at("text").get<std::string>();
    require(hash_sha256_hex(source_text.data(), source_text.size()) == source.at("sha256"), "confirmation source text SHA differs");
    const auto & scope = confirmation.at("scope");
    require(scope.at("stages") == json::array({"hf", "structure", "product"}) && scope.at("split") == "holdout" &&
        scope.at("sample_count").is_number_unsigned() && scope.at("sample_count") == 200,
        "confirmation exact run scope differs");
    // The gate binds real confirmation records; it is not a cryptographic attestation of a human author.
    require(approval.at("human_items_complete").is_boolean() && approval.at("human_items_complete").get<bool>(),
        "required human decisions are unresolved");
    check_decisions(approval, confirmation, bundle);
    check_artifacts(permit.at("artifacts"));
    check_backend_loading(permit.at("backend_loading"), permit.at("artifacts"));
    check_selection(selection, selection_path.parent_path(), fixture);
    return {{"permit_path", fs::absolute(permit_path).string()}, {"permit_sha256", file_sha(permit_path)},
        {"bundle_sha256", permit.at("bundle").at("sha256")},
        {"confirmation_sha256", permit.at("confirmation_record").at("sha256")},
        {"status", check_only ? "validated_without_backend_or_model_loading" : "authorized_exact_formal_selection"},
        {"test_fixture", fixture}};
}

json reex_acceptance_recheck_backends(const fs::path & permit_path, const std::string & expected_permit_sha256) {
    const auto permit = current_backend_permit(permit_path, expected_permit_sha256);
    const auto names = backend_names();
    require(exact(names, permit.at("backend_loading").at("linked_backends")),
        "actual linked backend registry differs from frozen contract");
    return {{"status", "linked_backends_rechecked_before_model_loading"},
        {"mode", "linked_only_no_dynamic_search"}, {"linked_backends", names}, {"model_loads", 0}};
}

json reex_acceptance_initialize_backends(const fs::path & permit_path, const std::string & expected_permit_sha256) {
    const auto permit = current_backend_permit(permit_path, expected_permit_sha256);
    // A nonempty linked registry prevents llama_backend_init's old dynamic-search fallback.
    require(exact(backend_names(), permit.at("backend_loading").at("linked_backends")),
        "actual linked backend registry differs before initialization");
    llama_backend_init();
    return reex_acceptance_recheck_backends(permit_path, expected_permit_sha256);
}
