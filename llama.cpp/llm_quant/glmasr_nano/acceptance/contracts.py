"""File-bound acceptance contracts; importing this module never imports an inference engine."""
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

STAGES = ["hf", "structure", "product"]
EOG = [59246, 59253, 59255]
COVERAGE_FIELDS = ["missing", "execution_errors", "input_truncated", "output_truncated", "empty_hypotheses"]


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def canonical_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_text(value).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def identity(path, role=None):
    path = Path(path).resolve()
    result = {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
    if role:
        result["role"] = role
    return result


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def strict_equal(left, right):
    return digest(left) == digest(right)


def checked_file(reference):
    require(isinstance(reference, dict) and type(reference.get("path")) is str,
            "missing file reference")
    expected = reference.get("sha256")
    require(type(expected) is str and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected),
            "invalid file SHA")
    path = Path(reference["path"])
    require(path.is_absolute() and path.is_file(), "missing absolute artifact: " + str(path))
    require(sha(path) == expected, "artifact changed after freezing: " + str(path))
    if "bytes" in reference:
        require(type(reference["bytes"]) is int and reference["bytes"] == path.stat().st_size,
                "artifact byte count mismatch: " + str(path))
    return path


def generation_contract(config):
    expected = {"do_sample": False, "num_beams": 1, "max_new_tokens": 500, "min_new_tokens": 0,
        "repetition_penalty": 1.0, "length_penalty": 1.0, "no_repeat_ngram_size": 0,
        "eos_token_id": EOG, "pad_token_id": 59246, "seed": 0, "use_cache": True}
    require(strict_equal(config, expected), "generation contract differs from explicit frozen greedy")


def scoring_module(bundle):
    """Select an explicit offline policy while keeping old bundles on literal v2."""
    from .. import metrics as literal
    version = bundle.get("evaluation_version", literal.NORMALIZATION_VERSION)
    if version == literal.NORMALIZATION_VERSION:
        return literal
    from .. import metrics_v3
    if version == metrics_v3.NORMALIZATION_VERSION:
        return metrics_v3
    from .. import metrics_v4
    require(version == metrics_v4.NORMALIZATION_VERSION, "unsupported evaluation version")
    return metrics_v4


def validate_numeric_cards(bundle, bound, metrics, span_core, implementation):
    index = read(bundle["assets"]["cards_index"]["path"])
    require(index.get("evaluation_version") == metrics.NORMALIZATION_VERSION, "numeric card index version differs")
    standard = bool(getattr(metrics, "RESULT_SCHEMA", None))
    if standard:
        require(index.get("schema") == "glmasr-name-cards-index-v4"
                and index.get("counting_contract") == metrics.COUNTING_CONTRACT, "standard card index counting contract differs")
    previous = read(bound(index["previous_index"]))
    previous_by_id = {item["card_id"]: item for item in previous["cards"]}
    require(len(index["cards"]) == len(previous_by_id) == 4
            and len({item["card_id"] for item in index["cards"]}) == 4, "numeric card coverage differs")
    scores = {}
    for item in index["cards"]:
        require(item["card_id"] in previous_by_id, "numeric card identity differs")
        old_item = previous_by_id[item["card_id"]]
        card = read(bound(item["card"]))
        card_schema = "glmasr-name-adjudication-card-v4" if getattr(metrics, "RESULT_SCHEMA", None) else "glmasr-name-adjudication-card-v3"
        require(card.get("schema") == card_schema
                and card.get("evaluation_version") == metrics.NORMALIZATION_VERSION, "numeric card version differs")
        if standard:
            require(card.get("counting_contract") == metrics.COUNTING_CONTRACT, "standard name card counting contract differs")
        require(all(card[key] == item[key] == old_item[key] for key in ["card_id", "group", "sample_id"]),
                "numeric card group or sample differs")
        require(card["annotation_sha256"] == item["annotation_sha256"] == digest(card["annotation"]),
                "numeric card annotation identity differs")
        source = card["source_identity"]
        require(strict_equal(source["previous_v2_card"], old_item["card"]), "numeric card previous evidence differs")
        bound(source["previous_v2_card"])
        require(source["normalization_implementation"]["normalization_implementation_sha256"] ==
                implementation["normalization_implementation_sha256"], "numeric card implementation differs")
        require(source["critical_span_core"]["sha256"] == bundle["critical_span_core"]["sha256"],
                "numeric card critical consumer differs")
        bound(source["critical_span_core"])
        for side, field in [("hf", "hf_score_file"), ("native", "candidate_score_file")]:
            reference = source[field]
            path = bound(reference)
            if str(path) not in scores:
                document = read(path)
                require(document.get("schema") == getattr(metrics, "RESULT_SCHEMA", "glmasr-human-asr-metrics-v3")
                        and document.get("normalization") == metrics.NORMALIZATION_VERSION
                        and document.get("normalization_implementation_sha256") == implementation["normalization_implementation_sha256"],
                        "numeric card score implementation differs")
                require(document.get("result_sha256") == digest({key: value for key, value in document.items() if key != "result_sha256"}),
                        "numeric card score content identity differs")
                scores[str(path)] = document
            document = scores[str(path)]
            expected_group = "hf" if side == "hf" else card["group"]
            require(document.get("model_identity", {}).get("group") == expected_group,
                    "numeric card actual score group differs")
            row = next((row for row in document["records"] if row["id"] == card["sample_id"]), None)
            require(row is not None and strict_equal(row, card["evidence"][side]["score_record"]),
                    "numeric card actual score record differs")
            digest_field = "hf_result_sha256" if side == "hf" else "candidate_result_sha256"
            require(source[digest_field] == document["result_sha256"], "numeric card score result identity differs")
            if side == "hf":
                span_core.validate_annotation(card["annotation"], row)
        for field in ["fact_adjudication", "risk_disposition"]:
            require(card[field]["status"] == "pending"
                    and all(card[field][key] is None for key in ["reviewer", "timestamp_utc", "decision", "reason", "confirmation_source"]),
                    "numeric name card contains an invented human decision")


def validate_bundle(path):
    bundle = read(path)
    require(bundle.get("schema") == "glmasr-acceptance-bundle-v1", "unknown bundle schema")
    require(type(bundle.get("test_fixture")) is bool, "bundle test_fixture must be bool")
    for field in ["approved", "formal_gate_enabled", "holdout_authorized"]:
        require(bundle.get(field) is False, "candidate bundle is immutable proposal; approvals are separate records")
    require(type(bundle.get("common_context")) is int and bundle["common_context"] == 8192,
            "common context must remain 8192")
    generation_contract(bundle["generation"])
    files = bundle.get("files")
    require(isinstance(files, list) and files, "missing frozen artifact inventory")
    require(len({r["path"] for r in files}) == len(files), "duplicate artifact path")
    indexed = {}
    for reference in files:
        checked_file(reference)
        indexed[(reference["path"], reference["sha256"])] = reference

    def bound(reference):
        require((reference["path"], reference["sha256"]) in indexed, "reference not in frozen inventory")
        return checked_file(reference)

    selection = read(bound(bundle["selection"]))
    require(selection.get("mode") == "holdout-locked", "formal selection must retain actual holdout mode")
    samples = selection.get("samples")
    require(isinstance(samples, list) and len(samples) == bundle["sample_count"], "selection coverage mismatch")
    require(type(bundle["sample_count"]) is int and bundle["sample_count"] == 200, "unexpected formal sample count")
    require(len({row["id"] for row in samples}) == len(samples), "duplicate formal sample")
    count = {"zh": 0, "en": 0}
    for row in samples:
        language = row["language"]
        require(language in count and row["split"] == "holdout", "holdout language/split mismatch")
        require(type(row["sampling_rate"]) is int and row["sampling_rate"] == 16000
                and type(row["channels"]) is int and row["channels"] == 1 and type(row["samples"]) is int
                and row["samples"] > 0, "canonical sampling identity mismatch")
        source = row["data_identity"]["sample"]
        require(source["id"] == row["id"] and source["split"] == "holdout" and source["language"] == language,
                "nested formal selection mismatch")
        require(source["source"]["official_split"] == ("test" if language == "zh" else "test-clean"),
                "official subset was relabeled")
        require(type(source["order"]) is int and source["order"] == count[language], "split-local sample order mismatch")
        count[language] += 1
    require(count == {"zh": 100, "en": 100},
            "per-language complete coverage required")
    manifests = bundle.get("dataset_manifests")
    require(isinstance(manifests, list) and len(manifests) == 2, "two frozen scoring manifests are required")
    manifest_samples = []
    for language, reference in zip(["zh", "en"], manifests):
        document = read(bound(reference))
        require(document.get("schema") == "glmasr-public-engineering-data-v1"
                and document.get("language") == language and len(document.get("records", [])) == 100,
                "frozen scoring manifest language or coverage differs")
        manifest_samples.extend({"manifest_sha256": reference["sha256"], "sample": sample}
                                for sample in document["records"])
    require(strict_equal(manifest_samples, [r["data_identity"] for r in samples]),
            "scoring manifests and inference selection identities differ")
    require(isinstance(bundle.get("critical_span_core"), dict), "reviewed critical occurrence consumer is missing")
    bound(bundle["critical_span_core"])
    if "resource_observer" in bundle:
        bound(bundle["resource_observer"])
    require(type(bundle.get("assets")) is dict and type(bundle["assets"].get("scoring_environment")) is dict,
            "missing host scoring environment asset")
    for field in ["budget_proposal", "policy", "annotations", "cards_index", "dev_observations", "scoring_environment"]:
        bound(bundle["assets"][field])
    from .host_environment import validate_environment_document
    validate_environment_document(read(bundle["assets"]["scoring_environment"]["path"]))
    hf = bundle["hf_binding"]
    bound(hf["helper"])
    configured_generation = read(bound(hf["generation_config"]))
    for key, value in bundle["generation"].items():
        if key != "seed":
            require(strict_equal(configured_generation.get(key), value), "HF configured generation differs: " + key)
    model_root = Path(hf["model_root"]).resolve()
    require(model_root.is_dir() and isinstance(hf["model_files"], list) and hf["model_files"], "HF model inventory missing")
    for reference in hf["model_files"]:
        require(bound(reference).resolve().parent == model_root, "HF model file escapes source root")
    frozen_model_paths = [Path(reference["path"]).resolve() for reference in hf["model_files"]]
    require(len(set(frozen_model_paths)) == len(frozen_model_paths)
            and set(frozen_model_paths) == {entry.resolve() for entry in model_root.iterdir() if entry.is_file()},
            "HF model directory file inventory changed after freezing")
    require({"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "processor_config.json", "chat_template.jinja", "generation_config.json"}
            <= {Path(r["path"]).name for r in hf["model_files"]}, "HF model/config/tokenizer inventory incomplete")
    metrics = scoring_module(bundle)
    require(bundle["normalization_policy_sha256"] == metrics.POLICY_SHA256
            and bundle["normalization_code_sha256"] == sha(Path(metrics.__file__)), "scoring implementation identity changed")
    numeric = hasattr(metrics, "UNIT_CONTRACT")
    span_core = None
    if numeric:
        if getattr(metrics, "RESULT_SCHEMA", None):
            from .. import critical_spans_v4 as span_core
            require(bundle.get("counting_contract") == metrics.COUNTING_CONTRACT, "standard counting contract differs")
        else:
            from .. import critical_spans_v3 as span_core
        implementation = metrics.implementation_identity()
        require(strict_equal(bundle.get("normalization_implementation_files"), implementation["normalization_implementation_files"])
                and bundle.get("normalization_implementation_sha256") == implementation["normalization_implementation_sha256"],
                "numeric normalization implementation closure changed")
        for reference in implementation["normalization_implementation_files"]:
            bound(reference)
        require(strict_equal(bundle["critical_span_core"], identity(span_core.__file__, bundle["critical_span_core"].get("role"))),
                "numeric critical consumer differs from selected policy")
        bound(span_core.alignment_core_identity())
        if hasattr(span_core, "support_source_identities"):
            for reference in span_core.support_source_identities():
                bound(reference)
    policy = read(bundle["assets"]["policy"]["path"])
    annotations = read(bundle["assets"]["annotations"]["path"])
    if getattr(metrics, "RESULT_SCHEMA", None):
        require(policy.get("schema") == "glmasr-critical-policy-proposal-v4"
                and annotations.get("schema") == "glmasr-reference-annotations-proposal-v4",
                "standard reference contract schema differs")
        for document in [policy, annotations]:
            require(document.get("counting_contract") == metrics.COUNTING_CONTRACT,
                    "standard reference counting contract differs")
    for document in [policy, annotations]:
        require(document["approved"] is False and document["formal_gate_enabled"] is False
                and document["holdout_authorized"] is False, "preparation policy/annotations must stay proposals")
    require(annotations["policy_sha256"] == digest(policy), "annotation policy content identity differs")
    previous_records = {}
    if numeric:
        for document in [policy, annotations]:
            require(document.get("evaluation_version") == metrics.NORMALIZATION_VERSION
                    and document.get("normalization_implementation_sha256") == implementation["normalization_implementation_sha256"],
                    "numeric reference policy implementation identity differs")
        require(type(annotations.get("previous_annotations")) is dict
                and type(annotations.get("previous_policy")) is dict, "numeric reference migration source missing")
        previous = read(bound(annotations["previous_annotations"]))
        previous_policy = read(bound(annotations["previous_policy"]))
        require(previous["policy_sha256"] == digest(previous_policy), "previous reference policy identity differs")
        require(strict_equal(previous["data_identity"], annotations["data_identity"]), "reference migration data identity differs")
        previous_records = {record["sample_id"]: record for record in previous["records"]}
        require(len(previous_records) == len(previous["records"]) == len(samples), "previous reference coverage differs")
        validate_numeric_cards(bundle, bound, metrics, span_core, implementation)
    records = annotations["records"]
    require(len(records) == len(samples), "annotations omit reference-side samples")
    for record, row in zip(records, samples):
        require(record["sample_id"] == row["id"] and record["language"] == row["language"]
                and record["split"] == "holdout", "annotation ordering/group data mismatch")
        require(record["data_identity_sha256"] == digest(record["data_identity"]), "annotation record digest differs")
        require(strict_equal({k: record["data_identity"][k] for k in ["manifest_sha256", "sample"]}, row["data_identity"]),
                "annotation and inference selection data differ")
        occurrences = []
        normalized = metrics.normalize(record["reference"], record["language"])
        reference_units = (metrics.units(record["reference"], record["language"]) if numeric else
                           list(normalized) if record["language"] == "zh" else normalized.split())
        previous_record = previous_records.get(record["sample_id"])
        if numeric:
            trace = metrics.normalization_result(record["reference"], record["language"])
            require(strict_equal(record.get("normalization"), trace), "reference numeric trace differs")
            require(previous_record is not None and previous_record["reference"] == record["reference"]
                    and strict_equal(previous_record["data_identity"], record["data_identity"]),
                    "reference migration original sample differs")
        require(isinstance(record["annotations"], list) and record["annotations"], "reference annotations missing")
        require(record["reference"] == row["data_identity"]["sample"]["reference"], "annotation human reference differs")
        for annotation in record["annotations"]:
            require(annotation["sample_id"] == row["id"] and annotation["language"] == row["language"],
                    "annotation sample mismatch")
            require(annotation["data_identity_sha256"] == record["data_identity_sha256"], "annotation provenance mismatch")
            require(annotation["normalization_policy_sha256"] == bundle["normalization_policy_sha256"],
                    "annotation normalization mismatch")
            require(annotation["normalization_code_sha256"] == bundle["normalization_code_sha256"],
                    "annotation normalizer code mismatch")
            require(annotation["category"] in {"proper_name", "number", "sign", "negation", "other"},
                    "unknown protected category")
            start, end = annotation["reference_span"]
            occurrence = annotation["occurrence_zero_based"]
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(reference_units)
                    and type(occurrence) is int and occurrence >= 0, "annotation span/occurrence type mismatch")
            phrase = annotation["reference_units"]
            require(strict_equal(phrase, reference_units[start:end]), "protected phrase/span mismatch")
            positions = [i for i in range(len(reference_units) - len(phrase) + 1)
                         if reference_units[i:i + len(phrase)] == phrase]
            require(occurrence < len(positions) and positions[occurrence] == start, "protected occurrence mismatch")
            require(annotation["reference_text_sha256"] == hashlib.sha256(record["reference"].encode()).hexdigest()
                    and annotation["normalized_reference_sha256"] == digest(reference_units)
                    and annotation["reference_units_sha256"] == digest(phrase), "protected reference digest mismatch")
            expected_unit = (metrics.UNIT_NAMES[row["language"]] if numeric else
                             "unicode-code-point" if row["language"] == "zh" else "whitespace-word")
            require(annotation["reference_unit"] == expected_unit,
                    "protected reference unit mismatch")
            if numeric:
                span_core.validate_annotation(annotation, {"id": record["sample_id"], "language": record["language"],
                    "split": record["split"], "reference": record["reference"], "data_identity": record["data_identity"]})
                require(strict_equal(annotation.get("legacy_annotation_bindings"),
                                     span_core.legacy_bindings(previous_record, annotation["base_v2_source_span"])),
                        "reference migration prior annotation binding differs")
            require(annotation["allowed_variants"] == [], "no alternative spellings are approved in this candidate")
            require(annotation["adjudication"]["status"] == "pending"
                    and all(annotation["adjudication"][k] is None for k in ["reviewer", "timestamp_utc", "decision", "reason"]),
                    "future output adjudications cannot be invented in reference annotations")
            occurrences.append((start, end, occurrence))
        require(len(set(occurrences)) == len(occurrences), "duplicate complete annotation occurrence")
        covered = {index for annotation in record["annotations"]
                   for index in range(*annotation["reference_span"])}
        require(covered == set(range(len(reference_units))), "strong reference proposal has uncovered units")
    require(set(bundle["native_bindings"]) == {"structure", "product"}, "missing native group")
    for group, binding in bundle["native_bindings"].items():
        require(strict_equal(binding["selection"], bundle["selection"]), "native group selection differs")
        for reference in list(binding["models"].values()) + binding["artifacts"]:
            bound(reference)
        loading = binding.get("backend_loading")
        require(type(loading) is dict and set(loading) == {"mode", "environment", "runtime_directory", "runtime_files", "linked_backends"},
                "native backend loading fields differ")
        require(loading["mode"] == "linked_only_no_dynamic_search"
                and strict_equal(loading["environment"], {"GGML_BACKEND_PATH": None})
                and strict_equal(loading["linked_backends"], ["CUDA", "CPU"]),
                "native backend loading policy differs")
        directory = loading["runtime_directory"]
        require(type(directory) is str and Path(directory).is_absolute()
                and directory == str(Path(directory).resolve()) and Path(directory).is_dir(),
                "native backend runtime directory differs")
        runtime_files = loading["runtime_files"]
        require(type(runtime_files) is list and bool(runtime_files), "native backend runtime files missing")
        require(all(type(reference) is dict and set(reference) == {"path", "sha256", "bytes", "role"}
                    and reference["role"] in {"binary", "library"} for reference in runtime_files),
                "native backend runtime file fields differ")
        require(len({reference["path"] for reference in runtime_files}) == len(runtime_files),
                "duplicate native backend runtime file")
        expected_runtime = sorted(({key: reference[key] for key in ["path", "sha256", "bytes", "role"]}
                                  for reference in binding["artifacts"] if reference.get("role") in {"binary", "library"}),
                                  key=lambda reference: reference["path"])
        require(strict_equal(runtime_files, expected_runtime), "native backend runtime inventory differs from artifacts")
        entries = list(Path(directory).iterdir())
        require(all(entry.is_file() and not entry.is_symlink() for entry in entries),
                "native backend runtime contains non-regular or symlink entries")
        require({str(entry) for entry in entries} == {reference["path"] for reference in runtime_files},
                "native backend runtime directory file set changed")
        for reference in runtime_files:
            require(Path(reference["path"]).parent == Path(directory), "native backend runtime file escapes directory")
            bound(reference)
        config = binding["effective_config"]
        require(all(type(config[k]) is int for k in ["context", "max_new_tokens", "n_batch", "n_ubatch", "threads"]),
                "native numeric configuration must use integers")
        expected_config = {"group": group, "context": 8192, "kv_type": "bf16", "max_new_tokens": 500,
            "eog_ids": EOG, "input_mode": "file", "backend": "gpu", "n_batch": 512, "n_ubatch": 512,
            "threads": 4, "runtime_env": {"NVIDIA_TF32_OVERRIDE": "0", "LLAMA_REEX_SAGE_A8W8": "0",
                "LLAMA_REEX_SAGE_VISION": "0", "LLAMA_REEX_A16W4G64": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}}
        require(strict_equal(config, expected_config),
                "native effective configuration mismatch")
    return bundle


def human_item(item, allowed, actor):
    require(isinstance(item, dict) and item.get("status") == "confirmed", "human item unresolved")
    require(item.get("reviewer") == actor and type(item.get("timestamp_utc")) is str and item["timestamp_utc"],
            "missing real human reviewer/time")
    require(item.get("decision") in allowed and type(item.get("reason")) is str and item["reason"].strip(),
            "missing human decision/reason")


def validate_authorization(bundle_path, decisions_path, confirmation_path, expected_confirmation_sha, *, synthetic=False):
    bundle = validate_bundle(bundle_path)
    require(bundle["test_fixture"] is synthetic, "synthetic contracts cannot authorize real execution")
    require(decisions_path and confirmation_path and expected_confirmation_sha, "budget/policy/human decisions or explicit run authorization missing")
    decisions, confirmation = read(decisions_path), read(confirmation_path)
    bundle_sha = sha(bundle_path)
    require(sha(confirmation_path) == expected_confirmation_sha, "explicit confirmation file SHA mismatch")
    require(decisions.get("schema") == "glmasr-acceptance-decisions-v1"
            and confirmation.get("schema") == "glmasr-human-confirmation-v1", "unknown approval record schema")
    require(decisions.get("test_fixture") is synthetic and confirmation.get("test_fixture") is synthetic,
            "approval fixture identity mismatch")
    for field in ["approved", "formal_gate_enabled", "holdout_authorized", "human_items_complete"]:
        require(decisions.get(field) is True, "missing explicit approval: " + field)
    require(decisions["bundle_sha256"] == confirmation["bundle_sha256"] == bundle_sha, "approval bundle identity mismatch")
    require(decisions["confirmation_sha256"] == expected_confirmation_sha, "approval confirmation chain mismatch")
    payload = decisions["decision_payload"]
    require(isinstance(payload.get("quality_budget"), dict), "missing quality budget")
    require(isinstance(payload.get("independent_review"), dict), "independent preparation review is missing")
    require(decisions["decision_payload_canonical_json"] == canonical_text(payload),
            "decision payload canonical representation differs")
    payload_sha = digest(payload)
    require(decisions["decision_payload_sha256"] == confirmation["decision_payload_sha256"] == payload_sha,
            "chosen decisions changed after confirmation")
    actor = confirmation.get("actor")
    require(type(actor) is str and actor.strip() and type(confirmation.get("timestamp_utc")) is str
            and confirmation["timestamp_utc"], "missing actual confirmation actor/time")
    require(confirmation["decision"] == "authorize_exact_formal_holdout", "budget approval is not run authorization")
    source = confirmation["source"]
    require(source["kind"] == "user_message" and type(source["id"]) is str and source["id"]
            and type(source["text"]) is str, "confirmation source must identify a real user message")
    require(source["sha256"] == hashlib.sha256(source["text"].encode()).hexdigest(), "confirmation source text changed")
    require(bundle_sha in source["text"] and payload_sha in source["text"], "user confirmation must name exact candidate and choices")
    expected_scope = {"stages": STAGES, "split": "holdout", "sample_count": bundle["sample_count"]}
    require(strict_equal(confirmation["scope"], expected_scope), "run authorization scope mismatch")
    require(strict_equal(payload["run_scope"], expected_scope), "approved decision run scope mismatch")
    independent_review = read(checked_file(payload["independent_review"]))
    require(independent_review.get("schema") == "glmasr-acceptance-independent-review-v1"
            and independent_review.get("status") == "accepted_for_exact_candidate"
            and independent_review.get("bundle_sha256") == bundle_sha
            and independent_review.get("test_fixture") is synthetic
            and independent_review.get("unresolved_blockers") == [], "independent preparation review is unresolved or mismatched")
    require(type(independent_review.get("reviewer")) is str and independent_review["reviewer"]
            and type(independent_review.get("timestamp_utc")) is str and independent_review["timestamp_utc"],
            "independent review provenance is missing")
    checked_file(independent_review["source_report"])
    require(payload["policy_sha256"] == bundle["assets"]["policy"]["sha256"]
            and payload["annotations_sha256"] == bundle["assets"]["annotations"]["sha256"], "approved policy or annotation changed")
    human_item(payload["policy_review"], {"approve_exact_reference_policy"}, actor)
    human_item(payload["annotation_review"], {"approve_exact_reference_annotations"}, actor)
    budget = payload["quality_budget"]
    require(budget["unit"] == "absolute_percentage_points", "quality budget unit must be absolute percentage points")
    require(set(budget["limits"]) == {"structure", "product"}, "budget missing runtime group")
    observations = read(bundle["assets"]["dev_observations"]["path"])
    for group in ["structure", "product"]:
        require(set(budget["limits"][group]) == {"zh", "en"}, "budget missing language")
        for language in ["zh", "en"]:
            value = budget["limits"][group][language]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid budget value/type")
            row = next(r for r in observations if r["group"] == group and r["language"] == language)
            require(Decimal(100) * Decimal(row["native_errors"] - row["hf_errors"])
                    <= Decimal(str(value)) * Decimal(row["reference_units"]), "current candidate violates selected dev quality budget")
    require(set(payload["coverage"]) == set(COVERAGE_FIELDS), "coverage gate incomplete")
    require(all(type(payload["coverage"][k]) is int and payload["coverage"][k] == 0 for k in COVERAGE_FIELDS),
            "coverage contract must explicitly reject incomplete/truncated/empty attempts")
    cards_index = read(bundle["assets"]["cards_index"]["path"])
    expected_cards = cards_index["cards"]
    actual_cards = payload["known_dev_cards"]
    require(len(actual_cards) == len(expected_cards) == 4, "all four existing name decisions required")
    require(len({c["card_id"] for c in actual_cards}) == 4, "duplicate human card decision")
    require({c["card_id"] for c in actual_cards} == {c["card_id"] for c in expected_cards},
            "known dev card identity mismatch")
    mode = payload["known_dev_risk_mode"]
    require(mode in {"strict_zero_new_critical", "explicit_per_card_known_dev_risk"}, "unknown known-error policy")
    for expected in expected_cards:
        card = next(c for c in actual_cards if c["card_id"] == expected["card_id"])
        checked_file(expected["card"])
        require(card["card_sha256"] == expected["card"]["sha256"], "human decision refers to different evidence card")
        human_item(card["fact"], {"introduced_span_error"}, actor)
        human_item(card["risk"], {"block_candidate", "accept_limited_known_dev_risk"}, actor)
        require(mode != "strict_zero_new_critical", "known dev names already violate zero-new-critical policy")
        require(card["risk"]["decision"] == "accept_limited_known_dev_risk", "known dev risk still blocks candidate")
    return {"bundle": bundle, "bundle_sha256": bundle_sha, "decisions": decisions,
            "decisions_sha256": sha(decisions_path), "confirmation": confirmation,
            "confirmation_sha256": expected_confirmation_sha, "decision_payload_sha256": payload_sha}


def native_permit(authorized, group, bundle_path, decisions_path, confirmation_path):
    binding = authorized["bundle"]["native_bindings"][group]
    return {"schema": "reex.glmasr.acceptance.native-permit.v1", "purpose": "formal_holdout",
        "test_fixture": authorized["bundle"]["test_fixture"], "group": group, **binding,
        "bundle": identity(bundle_path), "approval_record": identity(decisions_path),
        "confirmation_record": identity(confirmation_path),
        "confirmation_sha256_expected": authorized["confirmation_sha256"]}
