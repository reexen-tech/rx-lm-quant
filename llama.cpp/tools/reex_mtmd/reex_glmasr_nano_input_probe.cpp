#include "reex_glmasr_nano_prompt.h"
#include "reex_glmasr_nano_cli.h"

#include "../mtmd/mtmd.h"
#include "../mtmd/mtmd-helper.h"
#include "../../src/llama-ext.h"
#include "../../common/jinja/parser.h"
#include "../../common/json.h"
#include "../../common/chat.h"
#include "ggml-backend.h"
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using mtmd_ptr = std::unique_ptr<mtmd_context, decltype(&mtmd_free)>;
using bitmap_ptr = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
using chunks_ptr = std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>;
using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

void require(bool condition, const std::string & reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

void write_json(const fs::path & path, const json & value) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream output(path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << value.dump(2) << '\n';
}

void write_f32(const fs::path & path, const std::vector<float> & values) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
}

std::vector<float> read_f32(const fs::path & path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(input), "cannot read PCM " + path.string());
    const auto size = static_cast<std::streamoff>(input.tellg());
    require(size > 0 && size % sizeof(float) == 0 && size <= 256 * 1024 * 1024,
            "invalid PCM byte count");
    std::vector<float> values(static_cast<size_t>(size) / sizeof(float));
    input.seekg(0);
    input.read(reinterpret_cast<char *>(values.data()), size);
    require(static_cast<bool>(input), "short PCM read");
    require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }),
            "nonfinite PCM");
    return values;
}

std::string render(const char * source, const json & test) {
    if (test.contains("rendered")) {
        return test.at("rendered").get<std::string>();
    }
    jinja::lexer lexer;
    const auto tokens = lexer.tokenize(source);
    const auto program = jinja::parse_from_tokens(tokens);
    jinja::context context(source);
    const json variables {
        {"messages", test.at("messages")}, {"add_generation_prompt", test.value("add_generation_prompt", true)},
        {"bos_token", "<|endoftext|>"}, {"eos_token", "<|endoftext|>"}};
    jinja::global_from_json(context, common_json::parse(variables.dump()), false);
    jinja::runtime runtime(context);
    return jinja::runtime::gather_string_parts(runtime.execute(program))->as_string().str();
}

struct capture_state {
    std::vector<float> values;
    json batches = json::array();
    json observed = json::array();
    size_t asked = 0;
    std::string error;
};

bool capture_decoder_input(ggml_tensor * tensor, bool ask, void * opaque) {
    auto & state = *static_cast<capture_state *>(opaque);
    if (ask) {
        ++state.asked;
        const ggml_tensor * input = tensor->src[0];
        if (state.observed.size() < 64 && (tensor->op == GGML_OP_RMS_NORM ||
                std::strstr(tensor->name, "norm") || std::strcmp(tensor->name, "embd") == 0)) {
            state.observed.push_back({{"name", tensor->name}, {"op", ggml_op_name(tensor->op)},
                {"src0", input ? input->name : ""}, {"src0_op", input ? ggml_op_name(input->op) : ""}});
        }
        // Scheduling may replace the graph input with e.g. CUDA0#embd#0.
        return std::strcmp(tensor->name, "norm-0") == 0 && tensor->op == GGML_OP_RMS_NORM && input &&
            (std::strcmp(input->name, "embd") == 0 || std::strstr(input->name, "#embd#") != nullptr);
    }
    try {
        const ggml_tensor * input = tensor->src[0];
        require(input && input->type == GGML_TYPE_F32 && input->ne[0] == 2048 &&
                input->ne[2] == 1 && input->ne[3] == 1, "unexpected actual decoder-input shape/dtype");
        std::vector<uint8_t> storage(ggml_nbytes(input));
        ggml_backend_tensor_get(input, storage.data(), 0, storage.size());
        const size_t first_row = state.values.size() / 2048;
        for (int64_t row = 0; row < input->ne[1]; ++row) {
            for (int64_t channel = 0; channel < input->ne[0]; ++channel) {
                float value;
                std::memcpy(&value, storage.data() + row * input->nb[1] + channel * input->nb[0], sizeof(float));
                require(std::isfinite(value), "nonfinite actual decoder input");
                state.values.push_back(value);
            }
        }
        state.batches.push_back({{"first_row", first_row}, {"rows", input->ne[1]},
                                  {"observed_at", "actual first RMSNorm source"}});
    } catch (const std::exception & error) {
        state.error = error.what();
        return false;
    }
    return true;
}

json stopping_controls(const llama_vocab * vocab) {
    json result = json::array();
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    sampler_ptr sampler(llama_sampler_init_greedy(), llama_sampler_free);
    for (llama_token selected : {59246, 59253, 59255, 59254, 59260, 59261, 59262}) {
        std::vector<llama_token_data> candidates(static_cast<size_t>(n_vocab));
        for (llama_token token = 0; token < n_vocab; ++token) {
            candidates[token] = {token, token == selected ? 0.0f : -std::numeric_limits<float>::infinity(), 0.0f};
        }
        llama_token_data_array data {candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(sampler.get(), &data);
        require(data.selected >= 0 && static_cast<size_t>(data.selected) < data.size, "sampler did not select token");
        const llama_token sampled = data.data[data.selected].id;
        const bool stop = llama_vocab_is_eog(vocab, sampled);
        const bool expected_stop = selected == 59246 || selected == 59253 || selected == 59255;
        require(sampled == selected && stop == expected_stop, "actual greedy/EOG stopping control failed");
        result.push_back({{"forced_token", selected}, {"sampled_token", sampled}, {"stop", stop},
                          {"emitted_tokens_before_stop", stop ? 0 : 1}, {"expected_stop", expected_stop}});
    }
    return result;
}

json cli_prompt_controls(const llama_model * model, const json & specification, const std::string & marker) {
    require(reex_glmasr_nano_cli_default_prompt("", 1) == "Please transcribe this audio into text" &&
            reex_glmasr_nano_cli_default_prompt("", 0).empty() &&
            reex_glmasr_nano_cli_default_prompt("custom", 1) == "custom", "CLI default prompt control failed");
    const auto templates = common_chat_templates_init(model, "");
    json records = json::array();
    for (const auto & test : specification.at("cases")) {
        const std::string id = test.at("id").get<std::string>();
        if (id != "default-transcription" && id != "typed-mixed" && id != "plain-text") {
            continue;
        }
        require(test.at("messages").size() == 1, "CLI control expects one user message");
        common_chat_msg message;
        message.role = "user";
        const auto & content = test.at("messages").at(0).at("content");
        if (id == "default-transcription") {
            message.content = marker + reex_glmasr_nano_cli_default_prompt("", 1);
        } else if (content.is_string()) {
            message.content = content.get<std::string>();
        } else {
            for (const auto & item : content) {
                if (item.is_string()) {
                    message.content += item.get<std::string>();
                } else if (item.value("type", "") == "audio" || item.contains("audio")) {
                    message.content += marker;
                } else if (item.value("type", "") == "text") {
                    message.content += item.at("text").get<std::string>();
                }
            }
        }
        reex_glmasr_nano_cli_prepare_message(message, marker);
        const std::string actual = common_chat_format_single(templates.get(), {}, message,
            test.value("add_generation_prompt", true), true);
        const std::string expected = render(llama_model_chat_template(model, nullptr), test);
        require(reex_glmasr_nano_normalize_prompt(actual, marker) ==
                reex_glmasr_nano_normalize_prompt(expected, marker), "actual CLI typed template differs from HF: " + id);
        records.push_back({{"id", id}, {"actual_formatted", actual}, {"matches_hf_template", true},
                           {"typed_parts", message.content_parts.size()}});
    }
    return records;
}

json prefill(mtmd_context * mtmd, const llama_model * model, const mtmd_input_chunks * chunks,
             const json & test, const fs::path & directory) {
    const int n_embd = llama_model_n_embd_inp(model);
    std::vector<float> expected;
    for (size_t index = 0; index < mtmd_input_chunks_size(chunks); ++index) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, index);
        const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
        const size_t begin = expected.size();
        expected.resize(begin + count * static_cast<size_t>(n_embd));
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t text_count = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &text_count);
            require(text_count == count && llama_model_get_tok_embd_rows(model, tokens, count, expected.data() + begin) != 0,
                    "cannot read actual text embedding rows");
        } else {
            require(mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO,
                    "unexpected non-audio media chunk");
            require(mtmd_encode_chunk(mtmd, chunk) == 0, "cannot encode actual audio chunk");
            const float * output = mtmd_get_output_embd(mtmd);
            require(output != nullptr, "missing projected audio rows");
            std::copy(output, output + count * static_cast<size_t>(n_embd), expected.data() + begin);
        }
    }
    capture_state capture;
    llama_context_params params = llama_context_default_params();
    params.n_ctx = test.value("n_ctx", 8192u);
    params.n_batch = 512;
    params.n_ubatch = 512;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.cb_eval = capture_decoder_input;
    params.cb_eval_user_data = &capture;
    context_ptr decoder(llama_init_from_model(const_cast<llama_model *>(model), params), llama_free);
    require(decoder != nullptr, "cannot create decoder context");
    params.n_batch = llama_n_batch(decoder.get());
    const size_t positions = mtmd_helper_get_n_tokens(chunks);
    reex_audio_require_context(positions, 0, llama_n_ctx(decoder.get()), 1);
    llama_pos n_past = 0;
    const int32_t status = mtmd_helper_eval_chunks(mtmd, decoder.get(), chunks, 0, 0, params.n_batch, true, &n_past);
    require(status == 0, "actual MTMD prefill failed with code " + std::to_string(status));
    require(capture.error.empty(), capture.error);
    require(static_cast<size_t>(n_past) == positions, "actual decoder positions differ from prompt");
    write_json(directory / "capture-diagnostic.json", {{"expected_elements", expected.size()},
        {"actual_elements", capture.values.size()}, {"batches", capture.batches}, {"error", capture.error},
        {"asked", capture.asked}, {"observed", capture.observed}});
    require(capture.values.size() == expected.size(), "actual decoder-input capture has missing or extra rows: " +
            std::to_string(capture.values.size()) + " observed, " + std::to_string(expected.size()) + " expected");
    size_t mismatches = 0;
    size_t first_mismatch = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (std::memcmp(&expected[index], &capture.values[index], sizeof(float)) != 0) {
            if (mismatches == 0) {
                first_mismatch = index;
            }
            ++mismatches;
        }
    }
    write_f32(directory / "expected-decoder-input.f32", expected);
    write_f32(directory / "actual-decoder-input.f32", capture.values);
    require(mismatches == 0, "actual decoder input differs from text/projector plan at element " + std::to_string(first_mismatch));
    const float * logits = llama_get_logits_ith(decoder.get(), -1);
    require(logits != nullptr, "prefill did not produce logits");
    std::vector<float> logit_values(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
    require(std::all_of(logit_values.begin(), logit_values.end(), [](float value) { return std::isfinite(value); }),
            "nonfinite prefill logits");
    write_f32(directory / "prefill-logits.f32", logit_values);
    return {{"status", "prefill_only_no_asr_generation"}, {"n_ctx", llama_n_ctx(decoder.get())},
            {"n_past", n_past}, {"rows", positions}, {"columns", n_embd}, {"dtype", "F32"},
            {"input_byte_mismatches", mismatches}, {"batches", capture.batches}, {"logits_finite", true},
            {"kv_dtype", "F16"}, {"flash_attention", false}};
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const bool pair_only = argc == 4 && std::string(argv[3]) == "--pair-only";
        require(pair_only || argc == 6 || (argc == 7 && std::string(argv[6]) == "--prefill"),
                "usage: reex-glmasr-nano-input-probe TEXT_GGUF AUDIO_GGUF CASES_JSON NEW_OUTPUT_DIR cpu|gpu [--prefill]\n"
                "       reex-glmasr-nano-input-probe TEXT_GGUF AUDIO_GGUF --pair-only");
        const bool gpu = !pair_only && std::string(argv[5]) == "gpu";
        require(pair_only || gpu || std::string(argv[5]) == "cpu", "backend must be cpu or gpu");
        const bool allow_prefill = argc == 7;
        ggml_backend_load_all();
        llama_backend_init();
        llama_model_params model_params = llama_model_default_params();
        model_params.vocab_only = !allow_prefill;
        model_params.n_gpu_layers = gpu ? -1 : 0;
        model_ptr model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
        require(model != nullptr, "cannot load text model");
        reex_glmasr_nano_validate_text_pair(argv[2], model.get());
        if (pair_only) {
            std::cout << "actual audio/text pair accepted\n";
            return 0;
        }
        const fs::path output = fs::absolute(argv[4]);
        const fs::path case_root = fs::absolute(argv[3]).parent_path();
        require(fs::create_directory(output), "output directory must be new");
        json specification;
        std::ifstream input(argv[3]);
        input >> specification;
        require(specification.contains("cases") && specification.at("cases").is_array(), "missing cases array");
        mtmd_context_params mtmd_params = mtmd_context_params_default();
        mtmd_params.use_gpu = gpu;
        mtmd_params.warmup = false;
        mtmd_params.n_threads = 4;
        mtmd_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (gpu) {
            mtmd_params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            require(mtmd_params.device != nullptr, "GPU requested but unavailable");
        }
        mtmd_ptr mtmd(mtmd_init_from_file(argv[2], model.get(), mtmd_params), mtmd_free);
        require(mtmd != nullptr && mtmd_support_audio(mtmd.get()), "cannot load modern audio model");
        json manifest {{"status", "M3_input_contract_only"}, {"text_model", fs::absolute(argv[1]).string()},
            {"audio_model", fs::absolute(argv[2]).string()}, {"cases_source", fs::absolute(argv[3]).string()},
            {"backend", gpu ? "gpu" : "cpu"}, {"prefill_enabled", allow_prefill},
            {"actual_stopping_controls", stopping_controls(llama_model_get_vocab(model.get()))}, {"cases", json::array()}};
        manifest["actual_cli_prompt_controls"] = cli_prompt_controls(model.get(), specification, mtmd_get_marker(mtmd.get()));
        size_t failures = 0;
        for (const auto & test : specification.at("cases")) {
            const std::string id = test.at("id").get<std::string>();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") == std::string::npos,
                    "case IDs must be nonempty filesystem-safe ASCII");
            const fs::path directory = output / id;
            require(fs::create_directory(directory), "duplicate case ID");
            json record {{"id", id}, {"expected_reject", test.value("expect_reject", false)}};
            try {
                const std::string rendered = render(llama_model_chat_template(model.get(), nullptr), test);
                record["rendered"] = rendered;
                record["normalized_for_mtmd"] = reex_glmasr_nano_normalize_prompt(rendered, mtmd_get_marker(mtmd.get()));
                if (test.contains("reference_rendered")) {
                    require(rendered == test.at("reference_rendered").get<std::string>(), "rendered template differs from HF");
                    record["rendered_matches_hf"] = true;
                }
                bitmap_ptr bitmap(nullptr, mtmd_bitmap_free);
                std::vector<float> pcm;
                if (test.contains("pcm_f32") && !test.at("pcm_f32").is_null()) {
                    const fs::path source = test.at("pcm_f32").get<std::string>();
                    pcm = read_f32(source.is_absolute() ? source : case_root / source);
                    bitmap.reset(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
                } else if (test.contains("audio_file") && !test.at("audio_file").is_null()) {
                    const fs::path source = test.at("audio_file").get<std::string>();
                    const fs::path resolved = source.is_absolute() ? source : case_root / source;
                    auto wrapper = mtmd_helper_bitmap_init_from_file(mtmd.get(), resolved.c_str(),
                                                                    false, mtmd_helper_init_opt_default());
                    require(wrapper.video_ctx == nullptr, "audio file unexpectedly loaded as video");
                    bitmap.reset(wrapper.bitmap);
                    require(bitmap && mtmd_bitmap_is_audio(bitmap.get()), "failed audio file decode");
                    const auto * values = reinterpret_cast<const float *>(mtmd_bitmap_get_data(bitmap.get()));
                    pcm.assign(values, values + mtmd_bitmap_get_n_bytes(bitmap.get()) / sizeof(float));
                } else if (test.contains("n_samples")) {
                    bitmap.reset(mtmd_bitmap_init_from_audio(test.at("n_samples").get<size_t>(), nullptr));
                }
                if (!pcm.empty()) {
                    write_f32(directory / "canonical-pcm.f32", pcm);
                    record["pcm_samples"] = pcm.size();
                }
                mtmd_input_text text {rendered.data(), rendered.size(), false, true};
                const mtmd_bitmap * bitmaps[] = {bitmap.get()};
                chunks_ptr chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
                const int32_t status = mtmd_tokenize(mtmd.get(), chunks.get(), &text, bitmaps, bitmap ? 1 : 0);
                require(status == 0, "MTMD tokenize rejected input with code " + std::to_string(status));
                std::vector<llama_token> ids;
                json chunk_records = json::array();
                json audio_regions = json::array();
                size_t text_begin_tokens = 0;
                size_t text_end_tokens = 0;
                for (size_t index = 0; index < mtmd_input_chunks_size(chunks.get()); ++index) {
                    const auto * chunk = mtmd_input_chunks_get(chunks.get(), index);
                    const auto type = mtmd_input_chunk_get_type(chunk);
                    const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
                    const size_t start = ids.size();
                    if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                        size_t n_text = 0;
                        const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_text);
                        require(n_text == count, "text chunk count mismatch");
                        for (size_t token = 0; token < n_text; ++token) {
                            require(tokens[token] != 59260, "audio placeholder leaked into a text embedding position");
                            text_begin_tokens += tokens[token] == 59261;
                            text_end_tokens += tokens[token] == 59262;
                            ids.push_back(tokens[token]);
                        }
                    } else {
                        require(type == MTMD_INPUT_CHUNK_TYPE_AUDIO, "unexpected non-audio media chunk");
                        ids.insert(ids.end(), count, 59260);
                        audio_regions.push_back({{"start", start}, {"count", count}, {"replacement_token", 59260}});
                    }
                    chunk_records.push_back({{"index", index}, {"type", type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" : "audio"},
                        {"start", start}, {"count", count}, {"n_pos", mtmd_input_chunk_get_n_pos(chunk)}});
                }
                require(text_begin_tokens == (bitmap ? 1 : 0) && text_end_tokens == (bitmap ? 1 : 0),
                        "audio boundary tokens must be exactly one pair of text embedding positions per audio");
                record["input_ids"] = ids;
                record["chunks"] = chunk_records;
                record["audio_regions"] = audio_regions;
                record["text_audio_boundary_tokens"] = {{"begin", text_begin_tokens}, {"end", text_end_tokens}};
                record["n_tokens"] = ids.size();
                record["n_pos"] = mtmd_helper_get_n_pos(chunks.get());
                reex_audio_require_context(ids.size(), 0, reex_glmasr_nano_text_context(model.get()), 1);
                if (test.contains("reference_input_ids")) {
                    require(ids == test.at("reference_input_ids").get<std::vector<llama_token>>(), "complete input token sequence differs from HF");
                    record["input_ids_match_hf"] = true;
                }
                if (test.value("prefill", false)) {
                    require(allow_prefill, "case requests prefill but --prefill was not enabled");
                    require(!bitmap || !pcm.empty(), "prefill requires real PCM rather than a placeholder bitmap");
                    record["prefill"] = prefill(mtmd.get(), model.get(), chunks.get(), test, directory);
                }
                record["rejected"] = false;
            } catch (const std::exception & error) {
                record["rejected"] = true;
                record["error"] = error.what();
            }
            record["passed"] = record.at("rejected") == record.at("expected_reject");
            failures += !record.at("passed").get<bool>();
            write_json(directory / "input-contract.json", record);
            manifest["cases"].push_back(record);
        }
        manifest["failures"] = failures;
        write_json(output / "manifest.json", manifest);
        std::cout << "M3 input contract cases=" << manifest["cases"].size() << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
