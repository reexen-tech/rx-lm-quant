from __future__ import annotations

import math
from pathlib import Path
import struct

import pytest

from vision_quant.scripts.compare_vlppl import MAGIC, compare_vlppl


VOCAB = 3


def _write_string(handle, value: str) -> None:
    encoded = value.encode("utf-8")
    handle.write(struct.pack("=I", len(encoded)))
    handle.write(encoded)


def _write_fixture(
    path: Path,
    logits: list[list[float]],
    *,
    sample_id: str = "sample-1",
    layout_hash: int = 123,
) -> None:
    rows = [
        (10, 10, 0, -1, 0),
        (11, 11, -1, 0, 1),
        (12, 12, -1, 1, 2),
    ]
    with path.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("=iQ", VOCAB, 1))
        _write_string(handle, sample_id)
        handle.write(struct.pack("=QQi", layout_hash, 3, 3))
        handle.write(struct.pack("=I", 1))
        handle.write(struct.pack("=IQi", 0, 3, 3))
        _write_string(handle, "")
        handle.write(struct.pack("=Iii", 2, 1, 2))
        handle.write(struct.pack("=I", len(rows)))
        for row in rows:
            handle.write(struct.pack("=Qiiii", *row))
        for row_logits in logits:
            handle.write(struct.pack(f"={VOCAB}f", *row_logits))


def test_identical_logits_have_zero_kl_and_equal_ppl(tmp_path: Path) -> None:
    logits = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]]
    reference = tmp_path / "reference.vlppl"
    candidate = tmp_path / "candidate.vlppl"
    _write_fixture(reference, logits)
    _write_fixture(candidate, logits)

    result = compare_vlppl(reference, candidate)

    assert result["format"] == "VLPPL002"
    assert result["vocab"] == VOCAB
    assert result["items"] == 1
    for scope in ("T_ans", "T_first", "T_post"):
        metrics = result["scopes"][scope]
        assert metrics["kl_reference_candidate"]["item_macro"] == pytest.approx(0.0)
        assert metrics["kl_reference_candidate"]["token_micro"] == pytest.approx(0.0)
        assert metrics["reference"]["item_macro_ppl"] == pytest.approx(
            metrics["candidate"]["item_macro_ppl"]
        )
        assert metrics["reference"]["token_micro_ppl"] == pytest.approx(
            metrics["candidate"]["token_micro_ppl"]
        )
        assert metrics["same_top"] == {
            "item_macro": 1.0,
            "token_micro": 1.0,
        }


def test_changed_logits_have_positive_kl(tmp_path: Path) -> None:
    reference = tmp_path / "reference.vlppl"
    candidate = tmp_path / "candidate.vlppl"
    _write_fixture(
        reference,
        [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
    )
    _write_fixture(
        candidate,
        [[2.0, 1.0, 0.0], [2.0, 0.0, 1.0], [2.0, 1.0, 0.0]],
    )

    result = compare_vlppl(reference, candidate)

    answer = result["scopes"]["T_ans"]
    assert answer["kl_reference_candidate"]["item_macro"] > 0.0
    assert answer["kl_reference_candidate"]["token_micro"] > 0.0
    assert not math.isclose(
        answer["reference"]["token_micro_ppl"],
        answer["candidate"]["token_micro_ppl"],
    )


@pytest.mark.parametrize(
    ("candidate_kwargs", "message"),
    [
        ({"sample_id": "sample-2"}, "sample id mismatch"),
        ({"layout_hash": 456}, "descriptor mismatch"),
    ],
)
def test_descriptor_or_id_mismatch_raises(
    tmp_path: Path,
    candidate_kwargs: dict,
    message: str,
) -> None:
    logits = [[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]]
    reference = tmp_path / "reference.vlppl"
    candidate = tmp_path / "candidate.vlppl"
    _write_fixture(reference, logits)
    _write_fixture(candidate, logits, **candidate_kwargs)

    with pytest.raises(ValueError, match=message):
        compare_vlppl(reference, candidate)
