"""Render the fail-closed public contract template for isolated tests."""

from __future__ import annotations

import hashlib
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_CONTRACT_TEMPLATE = MODULE_ROOT / "config" / "pipeline_contract.example.toml"
_COMPLETED_EVIDENCE_PLACEHOLDER = (
    "REPLACE_WITH_ABSOLUTE_COMPLETED_PILOT_EVIDENCE_ROOT"
)
_TRAINING_DATASET_PLACEHOLDER = (
    "REPLACE_WITH_ABSOLUTE_EXISTING_TRAINING_DATASET_ROOT"
)


def render_site_contract(root: Path) -> tuple[Path, str]:
    """Create a valid site-local contract below ``root`` and return its identity."""

    resolved_root = root.resolve(strict=False)
    resolved_root.mkdir(parents=True, exist_ok=True)
    completed_evidence = resolved_root / "protected" / "completed-pilot-evidence"
    training_dataset = resolved_root / "protected" / "existing-training-dataset"
    completed_evidence.mkdir(parents=True, exist_ok=True)
    training_dataset.mkdir(parents=True, exist_ok=True)

    template = PUBLIC_CONTRACT_TEMPLATE.read_text(encoding="utf-8")
    if template.count(_COMPLETED_EVIDENCE_PLACEHOLDER) != 1:
        raise AssertionError("public contract has an unexpected completed-evidence placeholder")
    if template.count(_TRAINING_DATASET_PLACEHOLDER) != 1:
        raise AssertionError("public contract has an unexpected training-dataset placeholder")
    rendered = template.replace(
        _COMPLETED_EVIDENCE_PLACEHOLDER, completed_evidence.as_posix()
    ).replace(_TRAINING_DATASET_PLACEHOLDER, training_dataset.as_posix())

    contract = resolved_root / "pipeline_contract.test.toml"
    payload = rendered.encode("utf-8")
    contract.write_bytes(payload)
    return contract, hashlib.sha256(payload).hexdigest()
