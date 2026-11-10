"""Freeze complete teacher-forced text chunks without padding or repetition."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
from typing import Any
from .profiles import (PRODUCT_TEXT_PROFILE_ID, is_product_profile, reference_execution_fields, validate_product_profile,
                       validate_reference_execution)


INPUT_SCHEMA = "reex.text-logits.input.v1"
VOCABULARY_ALGORITHM = "sha256-json-utf8-token-id-order-v1"
FORMAL_COUNTS = (4096, 32, 2048, 4095, 65504)


class InputError(ValueError):
    """An input does not satisfy the frozen text-logits contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InputError(message)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha_file(path)}


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def vocabulary_digest(tokens: list[str]) -> str:
    require(bool(tokens) and all(isinstance(token, str) for token in tokens), "invalid vocabulary strings")
    payload = json.dumps(tokens, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ids_digest(values: list[int]) -> str:
    return hashlib.sha256(struct.pack("<" + "i" * len(values), *values)).hexdigest()


def score_digest(chunk: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json({key: chunk[key] for key in ("input_ids", "score_positions", "target_ids")})).hexdigest()


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _integer(value: Any, name: str, lower: int = 0) -> int:
    require(type(value) is int and value >= lower, "invalid integer: " + name)
    return value


def validate_input(document: dict[str, Any]) -> None:
    require(isinstance(document, dict) and document.get("schema") == INPUT_SCHEMA, "unsupported input schema")
    mode = document.get("mode")
    require(mode in ("formal_text32", "protocol_test"), "unsupported input mode")
    profile = document.get("comparison_profile")
    require(isinstance(profile, dict) and profile.get("execution") == "bulk", "only explicit bulk profile is supported")
    require(isinstance(profile.get("profile_id"), str) and bool(profile["profile_id"]), "missing profile identity")
    if is_product_profile(profile):
        require(profile.get("profile_id") == PRODUCT_TEXT_PROFILE_ID,
                "text input requires the text-domain product profile")
        validate_product_profile(profile, "text", InputError)
        validate_reference_execution(document, profile, InputError)
    context = _integer(profile.get("context_length"), "context_length", 2)
    count = _integer(profile.get("chunk_count"), "chunk_count", 1)
    start = _integer(profile.get("score_start"), "score_start")
    end = _integer(profile.get("score_end"), "score_end", 1)
    require(start < end <= context - 1, "score mask must predict a next token within the chunk")
    if mode == "formal_text32":
        require((context, count, start, end, count * (end - start)) == FORMAL_COUNTS,
                "INCOMPLETE: formal text protocol requires exactly4096/32/65504")
    vocabulary = document.get("vocabulary")
    require(isinstance(vocabulary, dict), "missing vocabulary identity")
    size = _integer(vocabulary.get("size"), "vocabulary.size", 2)
    require(vocabulary.get("algorithm") == VOCABULARY_ALGORITHM, "unsupported vocabulary digest algorithm")
    digest = vocabulary.get("sha256")
    require(isinstance(digest, str) and len(digest) == 64 and not set(digest) - set("0123456789abcdef"), "invalid vocabulary SHA256")
    bos = document.get("bos")
    require(isinstance(bos, dict) and bos.get("policy") in ("replace_first", "preserve"), "missing BOS policy")
    bos_id = _integer(bos.get("token_id"), "bos.token_id")
    require(bos_id < size and type(bos.get("add_bos")) is bool, "invalid BOS identity")
    require(bos["add_bos"] == (bos["policy"] == "replace_first"), "BOS add/replace policy conflicts")
    chunks = document.get("chunks")
    require(isinstance(chunks, list) and len(chunks) == count, "INCOMPLETE: missing or extra chunks")
    for index, chunk in enumerate(chunks):
        require(isinstance(chunk, dict) and type(chunk.get("index")) is int and chunk["index"] == index,
                "chunk IDs/order differ")
        for field in ("raw_input_ids", "input_ids"):
            values = chunk.get(field)
            require(isinstance(values, list) and len(values) == context and
                    all(type(token) is int and 0 <= token < size for token in values), "invalid token IDs/shape: " + field)
        expected = list(chunk["raw_input_ids"])
        if bos["policy"] == "replace_first":
            expected[0] = bos_id
        require(chunk["input_ids"] == expected, "BOS policy does not reproduce actual input IDs")
        mask = chunk.get("score_positions")
        targets = chunk.get("target_ids")
        require(isinstance(mask, list) and all(type(position) is int for position in mask) and mask == list(range(start, end)),
                "score positions differ")
        require(isinstance(targets, list) and all(type(token) is int for token in targets) and
                targets == [expected[position + 1] for position in range(start, end)], "next-token targets differ")
        require(type(chunk.get("token_offset_begin")) is int and type(chunk.get("token_offset_end")) is int and
                chunk["token_offset_begin"] == index * context and chunk["token_offset_end"] == (index + 1) * context,
                "source token offsets differ")
        require(chunk.get("input_ids_sha256") == ids_digest(expected), "actual token byte SHA differs")
        require(chunk.get("score_identity_sha256") == score_digest(chunk), "score identity SHA differs")


def build_chunks(token_ids: list[int], *, vocabulary: dict[str, Any], bos: dict[str, Any],
                 profile: dict[str, Any], mode: str = "formal_text32") -> dict[str, Any]:
    context = _integer(profile.get("context_length"), "context_length", 2)
    count = _integer(profile.get("chunk_count"), "chunk_count", 1)
    size = _integer(vocabulary.get("size"), "vocabulary.size", 2)
    require(isinstance(token_ids, list) and all(type(token) is int and 0 <= token < size for token in token_ids),
            "invalid source token IDs")
    needed = context * count
    require(len(token_ids) >= needed, f"INCOMPLETE: {len(token_ids)} available tokens, {needed} required; no padding/repetition")
    chunks = []
    for index in range(count):
        raw = token_ids[index * context:(index + 1) * context]
        actual = list(raw)
        if bos["policy"] == "replace_first":
            actual[0] = bos["token_id"]
        positions = list(range(profile["score_start"], profile["score_end"]))
        chunk = {"index": index, "token_offset_begin": index * context, "token_offset_end": (index + 1) * context,
                 "raw_input_ids": raw, "input_ids": actual, "score_positions": positions,
                 "target_ids": [actual[position + 1] for position in positions],
                 "input_ids_sha256": ids_digest(actual)}
        chunk["score_identity_sha256"] = score_digest(chunk)
        chunks.append(chunk)
    result = {"schema": INPUT_SCHEMA, "mode": mode, "vocabulary": vocabulary, "bos": bos,
              "comparison_profile": profile, "chunks": chunks,
              **reference_execution_fields(profile),
              "input_positions": needed, "scored_positions": count * (profile["score_end"] - profile["score_start"]),
              "available_source_tokens": len(token_ids), "unused_source_tokens": len(token_ids) - needed,
              "token_selection": "first complete contiguous chunks in original token order; no padding or repetition"}
    validate_input(result)
    return result


def imported_sources() -> list[dict[str, Any]]:
    return [{"module": name, **identity(Path(path))} for name, module in sorted(sys.modules.items())
            if (path := getattr(module, "__file__", None)) and Path(path).is_file() and Path(path).suffix in (".py", ".so")]


def freeze(args: argparse.Namespace) -> dict[str, Any]:
    import gguf
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from llm_quant.glmasr_nano.tokenizer_validation import _source_metadata, validate_text_tokenizer

    require(not args.output_dir.exists(), "output directory already exists")
    for path, expected in ((args.source_text, args.source_text_sha256), (args.source_parquet, args.source_parquet_sha256),
                           (args.text_gguf, args.text_gguf_sha256)):
        require(sha_file(path) == expected, "source SHA256 differs: " + str(path))
    raw_bytes = args.source_text.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    table = pq.read_table(args.source_parquet, columns=["text"])
    rows = table.column("text").to_pylist()
    require(all(isinstance(row, str) for row in rows), "non-text parquet rows")
    converted = "\n".join(row.rstrip("\n") for row in rows) + "\n"
    require(converted == raw_text, "raw text differs from source parquet row order/transformation")
    reader = gguf.GGUFReader(args.text_gguf)
    tokenizer_validation = validate_text_tokenizer(args.model_dir, reader)
    expected = _source_metadata(args.model_dir)
    tokens = expected["tokenizer.ggml.tokens"]
    token_types = expected["tokenizer.ggml.token_type"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    unused = []
    for token_id, (token, token_type) in enumerate(zip(tokens, token_types)):
        observed = tokenizer.convert_ids_to_tokens(token_id)
        if token_type == int(gguf.TokenType.UNUSED):
            require(observed is None and token == f"[PAD{token_id}]", "HF unused vocabulary identity differs")
            unused.append(token_id)
        else:
            require(observed == token, f"HF/GGUF source token differs at ID{token_id}")
    raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
    require(tokenizer.encode(raw_text, add_special_tokens=True) == raw_ids, "HF tokenizer adds an unexpected special token")
    profile = json.loads(args.profile.read_bytes())
    vocabulary = {"size": len(tokens), "sha256": vocabulary_digest(tokens), "algorithm": VOCABULARY_ALGORITHM}
    add_bos = expected["tokenizer.ggml.add_bos_token"]
    bos = {"token_id": expected["tokenizer.ggml.bos_token_id"], "add_bos": add_bos,
           "policy": "replace_first" if add_bos else "preserve"}
    document = build_chunks(raw_ids, vocabulary=vocabulary, bos=bos, profile=profile)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.source_text, args.output_dir / "source.txt")
    document.update({"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": {"dataset": "Salesforce/wikitext", "configuration": "wikitext-103-v1", "split": "test",
            "upstream_url": "https://huggingface.co/datasets/Salesforce/wikitext", "upstream_revision": None,
            "upstream_revision_status": "UNAVAILABLE in local cache; actual version fixed by parquet/raw SHA256",
            "language": "en", "domain": "Wikipedia articles; Wikitext word-level preprocessing",
            "text": identity(args.source_text), "parquet": identity(args.source_parquet), "parquet_rows": len(rows),
            "transformation": "UTF8 decode; join each parquet text row with existing trailing LF removed using one LF separator, append one final LF",
            "raw_exactly_reproduced": True, "not_asr_holdout": True},
        "source_text_copy": identity(args.output_dir / "source.txt"),
        "tokenizer": {"model_dir": str(args.model_dir.resolve()), "source_gguf": identity(args.text_gguf),
            "source_validation": tokenizer_validation, "hf_actual_id_strings_checked": len(tokens) - len(unused),
            "source_and_gguf_unused_ids": unused, "add_special_tokens": False,
            "source_files": [identity(args.model_dir / name) for name in
                ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja")]},
        "producer": identity(Path(__file__)), "profile_source": identity(args.profile),
        "prefix_contract": "Each chunk starts a fresh independent causal context at position0; no cache inherited across chunks",
        "attention_mask": "all input positions valid; causal lower-triangular decoder attention",
        "score_contract": "logit at position predicts actual input token at position+1; temperature1; no sampler modifications",
        "quality_thresholds": None})
    write_json(args.output_dir / "all-token-ids.json", {"token_ids": raw_ids, "dtype": "int32", "sha256_i32le": ids_digest(raw_ids)})
    document["all_source_token_ids"] = identity(args.output_dir / "all-token-ids.json")
    write_json(args.output_dir / "vocabulary.json", {"tokens": tokens, "types": token_types, **vocabulary})
    document["vocabulary_file"] = identity(args.output_dir / "vocabulary.json")
    write_json(args.output_dir / "manifest.json", document)
    write_json(args.output_dir / "imported-python-modules.json", imported_sources())
    with (args.output_dir / "manifest.sha256").open("x") as stream:
        stream.write(sha_file(args.output_dir / "manifest.json") + "  manifest.json\n")
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--text-gguf", type=Path, required=True)
    parser.add_argument("--text-gguf-sha256", required=True)
    parser.add_argument("--source-text", type=Path, required=True)
    parser.add_argument("--source-text-sha256", required=True)
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--source-parquet-sha256", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = freeze(args)
    except (InputError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "INCOMPLETE" if "INCOMPLETE" in str(exc) else "rejected", "reason": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps({"status": "frozen_pending_independent_review", "manifest": identity(args.output_dir / "manifest.json"),
        "chunks": len(document["chunks"]), "input_positions": document["input_positions"], "scored_positions": document["scored_positions"],
        "available_source_tokens": document["available_source_tokens"], "bos": document["bos"], "vocabulary": document["vocabulary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
