#!/usr/bin/env python3
"""Fail-closed, shard-scoped V4 dual-cache production stage.

The cache implementation used by diffusion-pipe may erase an existing cache
when its fingerprint changes.  This wrapper therefore permits only a brand-new
cache root and never exposes regenerate/trust/overwrite controls.  A failed
generation is evidence: it remains in place and a retry requires a new
workspace/generation rather than repair in place.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from contract_utils import (
    assert_run_workspace,
    atomic_publish_json,
    atomic_publish_text,
    bind_workspace_identity,
    fsync_directory,
    is_within,
    read_json_snapshot,
    read_jsonl_snapshot,
    read_stable_bytes,
    require_safe_output_path,
    sha256_file,
    validate_identifier,
    validate_release_plan,
    verify_workspace_identity,
    load_pipeline_bundle,
)
from state_store import ItemKey, StateStore


MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_OFFICIAL_SOURCES_LOCK = MODULE_ROOT / "config" / "official_sources.lock.json"
STAGE = "cache_dual_81f"
BUCKET = [832, 480, 81]
LATENT_SHAPE = (16, 21, 60, 104)
TEXT_SHAPE = (512, 4096)
CAPTION_DATASET_ROLE = "artifacts/caption_81f_dataset"
CANONICAL_ROLE = "artifacts/canonical_832x480_16fps_81f"
CACHE_DATASET_TEMPLATE_ROLE = "config/cache_dataset_stereo4d_832_81f.template.toml"
CACHE_TRAIN_TEMPLATE_ROLE = "config/cache_train_stereo4d_dual_832_ga16_adamw.template.toml"
CACHE_RESERVATION_FILE = ".cache_stage_reservation.json"
RUNTIME_PROBE_ARGUMENT = "--emit-cache-runtime-identity-v1"
RUNTIME_PROBE_PREFIX = "STEREOPILOT_CACHE_RUNTIME_IDENTITY_V1="
RUNTIME_PROBE_TIMEOUT_SECONDS = 300
RUNTIME_DISTRIBUTIONS = (
    "torch",
    "transformers",
    "datasets",
    "pyarrow",
    "deepspeed",
)
FIXED_ENVIRONMENT = {
    "PYTHONHASHSEED": "0",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "NCCL_P2P_DISABLE": "1",
    "NCCL_IB_DISABLE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
FORBIDDEN_CONFIG_KEYS = {
    "regenerate_cache",
    "trust_cache",
    "delete_cache",
    "remove_cache",
    "overwrite_cache",
    "cleanup_cache",
    "move_cache",
    "upload_cache",
    "sync_cache",
    "i_know_what_i_am_doing",
    "dump_dataset",
    "delete",
    "remove",
    "overwrite",
    "cleanup",
    "move",
    "upload",
    "sync",
    "force",
}
SENSITIVE_ENV_PATTERN = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY|PRIVATE_KEY)", re.IGNORECASE
)
TREE_EXCLUDED_DIRECTORIES = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)


class CacheContractError(RuntimeError):
    """A cache input, execution, or artifact violates the frozen contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CacheContractError(message)


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_file_identity(path: Path, role: str) -> dict[str, Any]:
    require(path.is_file(), f"required file is missing: {role}")
    require(not path.is_symlink(), f"identity file may not be a symlink: {role}")
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        f"identity file changed while hashing: {role}",
    )
    return {"role": role, "size": after.st_size, "sha256": digest}


def identity_core(identity: dict[str, Any]) -> tuple[Any, Any, Any]:
    return identity.get("role"), identity.get("size"), identity.get("sha256")


def require_identity(path: Path, expected: dict[str, Any]) -> None:
    observed = stable_file_identity(path, str(expected["role"]))
    require(identity_core(observed) == identity_core(expected), f"identity changed: {expected['role']}")


def relative_role(path: Path, root: Path, namespace: str) -> str:
    resolved = path.resolve(strict=True)
    root_resolved = root.resolve(strict=True)
    require(is_within(resolved, root_resolved), f"{namespace} file escapes its root")
    relative = resolved.relative_to(root_resolved).as_posix()
    require(relative not in {"", "."}, f"{namespace} identity must name a file")
    return f"{namespace}:{relative}"


def snapshot_declared_files(
    root: Path, paths: Iterable[Path], namespace: str
) -> list[dict[str, Any]]:
    root = root.resolve(strict=True)
    require(root.is_dir() and not root.is_symlink(), f"{namespace} root is invalid")
    resolved_paths: list[Path] = []
    for path in paths:
        resolved = path.resolve(strict=True)
        require(is_within(resolved, root), f"declared {namespace} file escapes root")
        require(resolved.is_file() and not path.is_symlink(), f"declared {namespace} file is invalid")
        resolved_paths.append(resolved)
    require(resolved_paths, f"at least one {namespace} file must be declared")
    require(len(set(resolved_paths)) == len(resolved_paths), f"duplicate {namespace} file declaration")
    return [
        stable_file_identity(path, relative_role(path, root, namespace))
        for path in sorted(resolved_paths, key=lambda item: item.relative_to(root).as_posix())
    ]


def complete_tree_paths(root: Path, namespace: str) -> list[Path]:
    root = root.resolve(strict=True)
    require(root.is_dir() and not root.is_symlink(), f"{namespace} root is invalid")
    files: list[Path] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in dirnames:
            child = directory_path / name
            require(not child.is_symlink(), f"{namespace} tree contains a directory symlink")
        dirnames[:] = sorted(
            name for name in dirnames if name not in TREE_EXCLUDED_DIRECTORIES
        )
        for name in sorted(filenames):
            child = directory_path / name
            require(child.is_file() and not child.is_symlink(),
                    f"{namespace} tree contains an invalid file")
            files.append(child.resolve(strict=True))
    files.sort(key=lambda item: item.relative_to(root).as_posix())
    require(files, f"{namespace} tree contains no reproducibility files")
    return files


def snapshot_complete_tree(root: Path, namespace: str) -> list[dict[str, Any]]:
    resolved_root = root.resolve(strict=True)
    return [
        stable_file_identity(path, f"{namespace}:{path.relative_to(resolved_root).as_posix()}")
        for path in complete_tree_paths(resolved_root, namespace)
    ]


def validate_complete_tree_declarations(
    declared: list[Path] | None,
    *,
    root: Path,
    tree_paths: list[Path],
    namespace: str,
) -> None:
    if not declared:
        return
    resolved = [path.resolve(strict=True) for path in declared]
    require(len(resolved) == len(set(resolved)), f"duplicate {namespace} file declaration")
    require(set(resolved) == set(tree_paths),
            f"declared {namespace} files do not exactly cover the complete rooted tree")
    require(all(is_within(path, root.resolve(strict=True)) for path in resolved),
            f"declared {namespace} file escapes its root")


def snapshot_tree(root: Path, namespace: str) -> list[dict[str, Any]]:
    require(root.is_dir() and not root.is_symlink(), f"{namespace} root is missing or symlinked")
    identities: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()):
        require(not item.is_symlink(), f"{namespace} tree contains a symlink")
        if item.is_dir():
            continue
        require(item.is_file(), f"{namespace} tree contains a non-file entry")
        identities.append(
            stable_file_identity(item, f"{namespace}:{item.relative_to(root).as_posix()}")
        )
    require(identities, f"{namespace} tree contains no files")
    return identities


def best_effort_tree(root: Path, namespace: str) -> list[dict[str, Any]]:
    if not root.is_dir() or root.is_symlink():
        return []
    result: list[dict[str, Any]] = []
    for item in sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()):
        if item.is_file() and not item.is_symlink():
            try:
                result.append(
                    stable_file_identity(
                        item, f"{namespace}:{item.relative_to(root).as_posix()}"
                    )
                )
            except Exception:
                continue
    return result


def normalize_flag_name(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def reject_forbidden_config(value: Any, path: str = "config") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = normalize_flag_name(str(key))
            if normalized in FORBIDDEN_CONFIG_KEYS:
                raise CacheContractError(f"forbidden cache/destructive config key: {path}.{key}")
            reject_forbidden_config(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_forbidden_config(child, f"{path}[{index}]")


def validate_cache_pipeline_contract(contract: dict[str, Any]) -> dict[str, Any]:
    cache = contract.get("cache")
    require(isinstance(cache, dict), "pipeline contract has no [cache] table")
    expected_fields = {
        "bucket",
        "model_type",
        "namespace",
        "fresh_only",
        "cache_text_embeddings",
        "dtype",
        "transformer_dtype",
        "domain_label",
        "dataset_view_role",
        "reserved_namespace_role",
        "dataset_template_role",
        "dataset_template_sha256",
        "train_template_role",
        "train_template_sha256",
    }
    require(set(cache) == expected_fields,
            "pipeline [cache] fields differ from the frozen schema")
    expected_values = {
        "bucket": BUCKET,
        "model_type": "wan_stereo_dual",
        "namespace": "wan_stereo",
        "fresh_only": True,
        "cache_text_embeddings": True,
        "dtype": "bfloat16",
        "transformer_dtype": "bfloat16",
        "domain_label": "parallel",
        "dataset_view_role": CAPTION_DATASET_ROLE,
        "reserved_namespace_role": f"{CAPTION_DATASET_ROLE}/right/cache/wan_stereo",
        "dataset_template_role": CACHE_DATASET_TEMPLATE_ROLE,
        "train_template_role": CACHE_TRAIN_TEMPLATE_ROLE,
    }
    for field, expected in expected_values.items():
        require(cache.get(field) == expected,
                f"pipeline [cache] mismatch for {field}")

    result = dict(cache)
    for kind in ("dataset", "train"):
        role = portable_role(cache[f"{kind}_template_role"], f"cache {kind} template role")
        declared_hash = cache.get(f"{kind}_template_sha256")
        require(isinstance(declared_hash, str)
                and re.fullmatch(r"[0-9a-f]{64}", declared_hash) is not None,
                f"cache {kind} template SHA256 is invalid")
        path = MODULE_ROOT / Path(*PurePosixPath(role).parts)
        require(is_within(path.resolve(strict=True), MODULE_ROOT.resolve(strict=True)),
                f"cache {kind} template escapes the production tool root")
        identity = stable_file_identity(path, f"config_template:{kind}.toml")
        require(identity["sha256"] == declared_hash,
                f"live cache {kind} template hash differs from pipeline contract")
        result[f"{kind}_template_path"] = path.resolve(strict=True)
        result[f"{kind}_template_identity"] = identity
    return result


def parse_environment(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    payload, payload_sha = read_json_snapshot(path)
    environment: dict[str, str] = {}
    for key, value in payload.items():
        require(
            isinstance(key, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is not None,
            f"invalid environment key: {key!r}",
        )
        require(isinstance(value, str), f"environment value must be a string: {key}")
        require(not SENSITIVE_ENV_PATTERN.search(key), f"sensitive environment key is forbidden: {key}")
        environment[key] = value
    for key, value in FIXED_ENVIRONMENT.items():
        if key in environment and environment[key] != value:
            raise CacheContractError(f"environment conflicts with frozen value: {key}")
        environment[key] = value
    summary = {
        "environment_file_sha256": payload_sha,
        "variables": [
            {
                "key": key,
                "value_length": len(value),
                "value_sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
            }
            for key, value in sorted(environment.items())
        ],
    }
    return environment, summary


def exception_fingerprint(error: BaseException) -> dict[str, str]:
    return {
        "error_type": type(error).__name__,
        "error_sha256": hashlib.sha256(str(error).encode("utf-8")).hexdigest(),
    }


def build_runtime_probe_payload() -> dict[str, Any]:
    """Collect runtime facts inside the interpreter used by the real launcher."""

    import importlib.metadata
    import platform

    packages: dict[str, dict[str, Any]] = {}
    for distribution in RUNTIME_DISTRIBUTIONS:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = {
                "status": "missing",
                "version": None,
                "error_type": None,
                "error_sha256": None,
            }
        except BaseException as error:  # the failure itself is stable, pathless evidence
            packages[distribution] = {
                "status": "error",
                "version": None,
                **exception_fingerprint(error),
            }
        else:
            packages[distribution] = {
                "status": "present",
                "version": str(version),
                "error_type": None,
                "error_sha256": None,
            }

    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name == "torch":
            torch_runtime: dict[str, Any] = {
                "status": "missing",
                "error_type": None,
                "error_sha256": None,
            }
        else:
            torch_runtime = {
                "status": "import_error",
                **exception_fingerprint(error),
            }
    except BaseException as error:
        torch_runtime = {
            "status": "import_error",
            **exception_fingerprint(error),
        }
    else:
        try:
            cuda_available = bool(torch.cuda.is_available())
            cuda_device_count = int(torch.cuda.device_count())
            cuda_devices = []
            if cuda_available:
                for index in range(cuda_device_count):
                    properties = torch.cuda.get_device_properties(index)
                    cuda_devices.append(
                        {
                            "index": index,
                            "name": str(properties.name),
                            "capability": [int(properties.major), int(properties.minor)],
                            "total_memory_bytes": int(properties.total_memory),
                        }
                    )
            cudnn_available = bool(torch.backends.cudnn.is_available())
            cudnn_version_value = torch.backends.cudnn.version()
            torch_config = str(torch.__config__.show())
            torch_runtime = {
                "status": "present",
                "version": str(torch.__version__),
                "git_version": (
                    None if getattr(torch.version, "git_version", None) is None
                    else str(torch.version.git_version)
                ),
                "debug_build": bool(getattr(torch.version, "debug", False)),
                "cuda_build_version": (
                    None if getattr(torch.version, "cuda", None) is None
                    else str(torch.version.cuda)
                ),
                "hip_build_version": (
                    None if getattr(torch.version, "hip", None) is None
                    else str(torch.version.hip)
                ),
                "cuda_available": cuda_available,
                "cuda_device_count": cuda_device_count,
                "cuda_devices": cuda_devices,
                "cudnn_available": cudnn_available,
                "cudnn_version": (
                    None if cudnn_version_value is None else int(cudnn_version_value)
                ),
                "torch_config_sha256": hashlib.sha256(
                    torch_config.encode("utf-8")
                ).hexdigest(),
                "error_type": None,
                "error_sha256": None,
            }
        except BaseException as error:
            torch_runtime = {
                "status": "inspection_error",
                **exception_fingerprint(error),
            }

    return {
        "schema_version": 1,
        "python": {
            "sys_executable": sys.executable,
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "version_info": [
                int(sys.version_info.major),
                int(sys.version_info.minor),
                int(sys.version_info.micro),
                str(sys.version_info.releaselevel),
                int(sys.version_info.serial),
            ],
            "cache_tag": getattr(sys.implementation, "cache_tag", None),
        },
        "packages": packages,
        "torch_runtime": torch_runtime,
    }


def emit_runtime_probe() -> int:
    payload = build_runtime_probe_payload()
    print(
        RUNTIME_PROBE_PREFIX
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        flush=True,
    )
    return 0


def validate_runtime_probe_payload(
    payload: Any,
    *,
    launcher_mode: str,
    launcher: Path,
) -> tuple[dict[str, Any], Path]:
    """Validate and make one raw launcher-probe payload path portable."""

    require(isinstance(payload, dict), "runtime probe payload is not an object")
    require(set(payload) == {"schema_version", "python", "packages", "torch_runtime"},
            "runtime probe top-level schema mismatch")
    require(payload.get("schema_version") == 1, "runtime probe schema_version mismatch")

    python = payload.get("python")
    require(isinstance(python, dict), "runtime probe python section is invalid")
    require(set(python) == {
        "sys_executable", "implementation", "version", "version_info", "cache_tag"
    }, "runtime probe python schema mismatch")
    raw_executable = python.get("sys_executable")
    require(isinstance(raw_executable, str) and raw_executable,
            "runtime probe sys.executable is invalid")
    runtime_python = Path(raw_executable)
    require(runtime_python.is_absolute(), "runtime probe sys.executable is not absolute")
    runtime_python = runtime_python.resolve(strict=True)
    require(runtime_python.is_file(), "runtime probe sys.executable is not a file")
    require(isinstance(python.get("implementation"), str) and python["implementation"],
            "runtime probe Python implementation is invalid")
    require(isinstance(python.get("version"), str) and python["version"],
            "runtime probe Python version is invalid")
    version_info = python.get("version_info")
    require(isinstance(version_info, list) and len(version_info) == 5,
            "runtime probe Python version_info is invalid")
    require(all(isinstance(value, int) and not isinstance(value, bool)
                for value in version_info[:3]),
            "runtime probe Python numeric version_info is invalid")
    require(isinstance(version_info[3], str)
            and isinstance(version_info[4], int) and not isinstance(version_info[4], bool),
            "runtime probe Python release version_info is invalid")
    require(python.get("cache_tag") is None or isinstance(python.get("cache_tag"), str),
            "runtime probe Python cache tag is invalid")

    packages = payload.get("packages")
    require(isinstance(packages, dict) and set(packages) == set(RUNTIME_DISTRIBUTIONS),
            "runtime probe package inventory mismatch")
    for name in RUNTIME_DISTRIBUTIONS:
        record = packages[name]
        require(isinstance(record, dict) and set(record) == {
            "status", "version", "error_type", "error_sha256"
        }, f"runtime probe package schema mismatch: {name}")
        status = record.get("status")
        require(status in {"present", "missing", "error"},
                f"runtime probe package status is invalid: {name}")
        if status == "present":
            require(isinstance(record.get("version"), str) and record["version"],
                    f"runtime probe package version is invalid: {name}")
            require(record.get("error_type") is None and record.get("error_sha256") is None,
                    f"runtime probe present package has error evidence: {name}")
        elif status == "missing":
            require(record.get("version") is None and record.get("error_type") is None
                    and record.get("error_sha256") is None,
                    f"runtime probe missing package semantics are invalid: {name}")
        else:
            require(record.get("version") is None
                    and isinstance(record.get("error_type"), str)
                    and re.fullmatch(r"[0-9a-f]{64}", str(record.get("error_sha256"))) is not None,
                    f"runtime probe package error semantics are invalid: {name}")

    torch_runtime = payload.get("torch_runtime")
    require(isinstance(torch_runtime, dict), "runtime probe torch section is invalid")
    torch_status = torch_runtime.get("status")
    require(torch_status in {"present", "missing", "import_error", "inspection_error"},
            "runtime probe torch status is invalid")
    if torch_status == "present":
        require(set(torch_runtime) == {
            "status", "version", "git_version", "debug_build", "cuda_build_version",
            "hip_build_version", "cuda_available", "cuda_device_count", "cuda_devices",
            "cudnn_available", "cudnn_version", "torch_config_sha256", "error_type",
            "error_sha256"
        }, "runtime probe present torch schema mismatch")
        require(isinstance(torch_runtime.get("version"), str) and torch_runtime["version"],
                "runtime probe torch version is invalid")
        require(isinstance(torch_runtime.get("debug_build"), bool),
                "runtime probe torch debug flag is invalid")
        require(isinstance(torch_runtime.get("cuda_available"), bool)
                and isinstance(torch_runtime.get("cudnn_available"), bool),
                "runtime probe CUDA/cuDNN flags are invalid")
        device_count = torch_runtime.get("cuda_device_count")
        devices = torch_runtime.get("cuda_devices")
        require(isinstance(device_count, int) and not isinstance(device_count, bool)
                and device_count >= 0 and isinstance(devices, list),
                "runtime probe CUDA device inventory is invalid")
        require(len(devices) == (device_count if torch_runtime["cuda_available"] else 0),
                "runtime probe CUDA device count mismatch")
        for index, device in enumerate(devices):
            require(isinstance(device, dict) and set(device) == {
                "index", "name", "capability", "total_memory_bytes"
            }, "runtime probe CUDA device schema mismatch")
            require(device.get("index") == index
                    and isinstance(device.get("name"), str) and device["name"]
                    and isinstance(device.get("capability"), list)
                    and len(device["capability"]) == 2
                    and all(isinstance(value, int) and not isinstance(value, bool)
                            for value in device["capability"])
                    and isinstance(device.get("total_memory_bytes"), int)
                    and not isinstance(device.get("total_memory_bytes"), bool)
                    and device["total_memory_bytes"] > 0,
                    "runtime probe CUDA device record is invalid")
        require(re.fullmatch(r"[0-9a-f]{64}", str(
            torch_runtime.get("torch_config_sha256"))) is not None,
            "runtime probe torch build hash is invalid")
        require(torch_runtime.get("error_type") is None
                and torch_runtime.get("error_sha256") is None,
                "runtime probe present torch has error evidence")
    elif torch_status == "missing":
        require(set(torch_runtime) == {"status", "error_type", "error_sha256"}
                and torch_runtime.get("error_type") is None
                and torch_runtime.get("error_sha256") is None,
                "runtime probe missing torch semantics are invalid")
    else:
        require(set(torch_runtime) == {"status", "error_type", "error_sha256"}
                and isinstance(torch_runtime.get("error_type"), str)
                and re.fullmatch(r"[0-9a-f]{64}", str(
                    torch_runtime.get("error_sha256"))) is not None,
                "runtime probe torch error semantics are invalid")

    require(launcher_mode in {"direct", "deepspeed"}, "invalid runtime probe transport")
    if launcher_mode == "direct":
        require(runtime_python == launcher.resolve(strict=True),
                "direct launcher did not use the declared Python executable")
    python_identity = stable_file_identity(runtime_python, "runtime:python")
    normalized = copy.deepcopy(payload)
    normalized["python"]["sys_executable"] = "<runtime:python>"
    normalized["python"]["executable_identity"] = python_identity
    normalized["probe_transport"] = (
        "direct_python" if launcher_mode == "direct" else "deepspeed_single_process"
    )
    require(not contains_absolute_machine_path(normalized),
            "normalized runtime identity contains an absolute machine path")
    return normalized, runtime_python


def collect_runtime_identity(
    *,
    launcher_mode: str,
    launcher: Path,
    environment: dict[str, str],
    cwd: Path,
) -> tuple[dict[str, Any], Path]:
    controller = Path(__file__).resolve()
    if launcher_mode == "direct":
        command = [str(launcher), str(controller), RUNTIME_PROBE_ARGUMENT]
    else:
        command = [
            str(launcher),
            "--num_gpus=1",
            str(controller),
            RUNTIME_PROBE_ARGUMENT,
        ]
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="backslashreplace",
        timeout=RUNTIME_PROBE_TIMEOUT_SECONDS,
        check=False,
    )
    require(completed.returncode == 0,
            f"runtime identity probe failed with status {completed.returncode}")
    candidates: list[str] = []
    for line in (completed.stdout + "\n" + completed.stderr).splitlines():
        marker_index = line.find(RUNTIME_PROBE_PREFIX)
        if marker_index >= 0:
            candidates.append(line[marker_index + len(RUNTIME_PROBE_PREFIX):])
    require(len(candidates) == 1,
            "runtime identity probe did not emit exactly one authenticated payload")
    try:
        raw_payload = json.loads(candidates[0])
    except json.JSONDecodeError as error:
        raise CacheContractError("runtime identity probe emitted invalid JSON") from error
    normalized, runtime_python = validate_runtime_probe_payload(
        raw_payload,
        launcher_mode=launcher_mode,
        launcher=launcher,
    )
    return {
        "schema_version": 1,
        "payload": normalized,
        "sha256": canonical_json_sha256(normalized),
    }, runtime_python


def parse_image_spec(value: Any, context: str, *, allow_empty: bool = False) -> Path | None:
    require(isinstance(value, (list, tuple)) and len(value) == 2, f"{context}: invalid image_spec")
    archive, media = value
    require(archive is None, f"{context}: tar-backed cache input is forbidden")
    if allow_empty and media is None:
        return None
    require(isinstance(media, str) and media, f"{context}: media path is missing")
    return Path(media)


def scalar_int(value: Any, context: str) -> int:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - production dependency
        raise CacheContractError("PyTorch is required for cache audit") from error
    if torch.is_tensor(value):
        require(value.numel() == 1, f"{context}: expected scalar tensor")
        return int(value.item())
    require(isinstance(value, int) and not isinstance(value, bool), f"{context}: expected integer")
    return int(value)


def validate_tensor(value: Any, shape: tuple[int, ...], dtype: Any, context: str) -> None:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - production dependency
        raise CacheContractError("PyTorch is required for cache audit") from error
    require(torch.is_tensor(value), f"{context}: value is not a tensor")
    require(tuple(value.shape) == shape, f"{context}: tensor shape mismatch")
    require(value.dtype == dtype, f"{context}: tensor dtype mismatch")
    require(value.device.type == "cpu", f"{context}: tensor is not on CPU")
    require(value.layout == torch.strided, f"{context}: unsupported tensor layout")
    require(bool(torch.isfinite(value).all().item()), f"{context}: tensor contains NaN/Inf")


class ReadOnlyTorchCache:
    """Validate/read diffusion-pipe's SQLite plus torch-shard cache without mutation."""

    def __init__(self, path: Path, role: str, cache_root: Path):
        self.path = path
        self.role = role
        require(path.is_dir() and not path.is_symlink(), f"{role}: cache directory is invalid")
        metadata = path / "metadata.db"
        require(metadata.is_file() and not metadata.is_symlink(), f"{role}: metadata.db is invalid")
        self.metadata = stable_file_identity(
            metadata, relative_role(metadata, cache_root, "cache")
        )
        uri = metadata.resolve().as_uri() + "?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)
        self.connection.execute("PRAGMA query_only=ON")
        tables = {
            str(row[0])
            for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        require({"fingerprint", "items"} <= tables, f"{role}: required SQLite tables missing")
        fingerprints = self.connection.execute("SELECT value FROM fingerprint").fetchall()
        require(
            len(fingerprints) == 1
            and isinstance(fingerprints[0][0], str)
            and bool(fingerprints[0][0]),
            f"{role}: invalid fingerprint",
        )
        self.fingerprint = fingerprints[0][0]
        self.items = [
            (int(row[0]), int(row[1]))
            for row in self.connection.execute(
                "SELECT shard, shard_index FROM items ORDER BY rowid"
            ).fetchall()
        ]
        require(len(set(self.items)) == len(self.items), f"{role}: duplicate item coordinates")
        referenced = {shard for shard, _ in self.items}
        require(referenced, f"{role}: cache is empty")
        require(referenced == set(range(max(referenced) + 1)), f"{role}: shard IDs are not contiguous")
        table_shards = {
            int(match.group(1))
            for table in tables
            if (match := re.fullmatch(r"shard_(\d+)", table))
        }
        require(table_shards == referenced, f"{role}: SQLite shard tables mismatch")
        disk_shards = {
            int(match.group(1))
            for item in path.glob("shard_*.bin")
            if (match := re.fullmatch(r"shard_(\d+)\.bin", item.name))
        }
        require(disk_shards == referenced, f"{role}: shard files mismatch")
        self.entries: dict[int, list[tuple[int, int]]] = {}
        self.shards: list[dict[str, Any]] = []
        for shard in sorted(referenced):
            shard_path = path / f"shard_{shard}.bin"
            require(shard_path.is_file() and not shard_path.is_symlink(), f"{role}: invalid shard file")
            entries = [
                (int(row[0]), int(row[1]))
                for row in self.connection.execute(
                    f"SELECT offset, size FROM shard_{shard} ORDER BY rowid"
                ).fetchall()
            ]
            indexes = sorted(index for item_shard, index in self.items if item_shard == shard)
            require(indexes == list(range(len(entries))), f"{role}: shard indexes are invalid")
            offset = 0
            for observed_offset, size in entries:
                require(observed_offset == offset and size > 0, f"{role}: shard extents are invalid")
                offset += size
            require(shard_path.stat().st_size == offset, f"{role}: shard byte size mismatch")
            self.entries[shard] = entries
            shard_identity = stable_file_identity(
                shard_path, relative_role(shard_path, cache_root, "cache")
            )
            self.shards.append(
                {
                    "shard_id": shard,
                    "item_count": len(entries),
                    **shard_identity,
                }
            )
        allowed_names = {"metadata.db"} | {
            f"shard_{shard}.bin" for shard in referenced
        }
        require(
            {item.name for item in path.iterdir()} == allowed_names,
            f"{role}: cache directory contains unexpected entries",
        )

    def __len__(self) -> int:
        return len(self.items)

    def read(self, index: int) -> Any:
        require(0 <= index < len(self.items), f"{self.role}: cache index is out of range")
        shard, shard_index = self.items[index]
        offset, size = self.entries[shard][shard_index]
        with (self.path / f"shard_{shard}.bin").open("rb") as handle:
            handle.seek(offset)
            payload = handle.read(size)
        require(len(payload) == size, f"{self.role}: short shard read")
        try:
            import torch
            return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        except Exception as error:
            raise CacheContractError(f"{self.role}: cannot deserialize item {index}") from error

    def describe(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "fingerprint": self.fingerprint,
            "row_count": len(self),
            "metadata_db": self.metadata,
            "shards": self.shards,
        }

    def close(self) -> None:
        connection = getattr(self, "connection", None)
        if connection is not None:
            connection.close()
            self.connection = None

    def __del__(self) -> None:
        # __init__ may fail after opening SQLite but before entering a context.
        # Closing here prevents a failed audit from leaking a read handle.
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "ReadOnlyTorchCache":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


def load_arrow_rows(path: Path, cache_root: Path, role: str) -> list[dict[str, Any]]:
    require(path.is_dir() and not path.is_symlink(), f"{role}: dataset directory is invalid")
    require(is_within(path.resolve(strict=True), cache_root.resolve(strict=True)),
            f"{role}: dataset escapes cache root")
    state_path = path / "state.json"
    state, _ = read_json_snapshot(state_path)
    data_files = state.get("_data_files")
    require(isinstance(data_files, list) and data_files, f"{role}: state has no data files")
    declared: list[Path] = []
    for item in data_files:
        require(isinstance(item, dict) and isinstance(item.get("filename"), str), f"{role}: invalid data-file entry")
        relative = PurePosixPath(item["filename"])
        require(not relative.is_absolute() and ".." not in relative.parts, f"{role}: unsafe data-file role")
        target = path / Path(*relative.parts)
        require(target.is_file() and not target.is_symlink(), f"{role}: Arrow file is invalid")
        declared.append(target)
    actual = sorted(path.glob("*.arrow"))
    require(set(actual) == set(declared), f"{role}: Arrow file scope mismatch")
    allowed_names = {"state.json", "dataset_info.json"} | {item.name for item in declared}
    require(
        {item.name for item in path.iterdir()} == allowed_names,
        f"{role}: dataset directory contains unexpected entries",
    )
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as error:  # pragma: no cover - production dependency
        raise CacheContractError("PyArrow is required for metadata audit") from error
    rows: list[dict[str, Any]] = []
    for target in declared:
        with pa.memory_map(str(target), "r") as source:
            try:
                table = ipc.open_stream(source).read_all()
            except pa.ArrowInvalid:
                source.seek(0)
                table = ipc.open_file(source).read_all()
        rows.extend(table.to_pylist())
    return rows


def load_arrow_file_rows(path: Path, cache_root: Path, role: str) -> list[dict[str, Any]]:
    require(path.is_file() and not path.is_symlink(), f"{role}: Arrow cache file is invalid")
    require(is_within(path.resolve(strict=True), cache_root.resolve(strict=True)),
            f"{role}: Arrow cache file escapes cache root")
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as error:  # pragma: no cover - production dependency
        raise CacheContractError("PyArrow is required for metadata audit") from error
    with pa.memory_map(str(path), "r") as source:
        try:
            table = ipc.open_stream(source).read_all()
        except pa.ArrowInvalid as error:
            raise CacheContractError(f"{role}: not a Hugging Face Arrow stream") from error
    return table.to_pylist()


def validate_media_path(path: Path, root: Path, stems: set[str], context: str) -> str:
    require(path.is_file() and not path.is_symlink(), f"{context}: media is missing/symlinked")
    require(path.suffix.lower() == ".mp4", f"{context}: media is not MP4")
    require(path.parent.resolve() == root.resolve(), f"{context}: media escapes dataset root")
    require(path.stem in stems, f"{context}: media stem is outside shard")
    return path.stem


def exact_top_level_stems(root: Path, suffix: str) -> list[str]:
    require(root.is_dir() and not root.is_symlink(), f"dataset root is invalid: {suffix}")
    paths = sorted(root.glob(f"*{suffix}"))
    require(all(path.is_file() and not path.is_symlink() for path in paths), f"dataset contains invalid {suffix} entry")
    return [path.stem for path in paths]


def validate_caption_inputs(
    right_root: Path,
    left_root: Path,
    ordered_stems: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    expected = set(ordered_stems)
    require(set(exact_top_level_stems(right_root, ".mp4")) == expected, "right MP4 scope differs from shard")
    require(set(exact_top_level_stems(left_root, ".mp4")) == expected, "left MP4 scope differs from shard")
    require(set(exact_top_level_stems(right_root, ".txt")) == expected, "caption TXT scope differs from shard")
    captions: dict[str, str] = {}
    identities: list[dict[str, Any]] = []
    for stem in ordered_stems:
        for eye, root in (("right", right_root), ("left", left_root)):
            path = root / f"{stem}.mp4"
            identities.append(stable_file_identity(path, f"caption_input:{stem}/{eye}.mp4"))
        caption_path = right_root / f"{stem}.txt"
        caption_payload = read_stable_bytes(caption_path)
        caption = caption_payload.decode("utf-8").strip()
        require(bool(caption), f"empty caption: {stem}")
        captions[stem] = caption
        caption_identity = stable_file_identity(
            caption_path, f"caption_input:{stem}/caption.txt"
        )
        require(
            caption_identity["size"] == len(caption_payload)
            and caption_identity["sha256"]
            == hashlib.sha256(caption_payload).hexdigest(),
            f"caption changed between content and identity reads: {stem}",
        )
        identities.append(caption_identity)
    return captions, identities


def audit_caption_dataset_view(
    *,
    workspace: Path,
    dataset_root: Path,
    ordered_stems: list[str],
    allow_cache_namespace: bool,
) -> dict[str, Any]:
    """Independently verify caption's sealed, hardlinked cache input view."""

    expected_root = workspace / Path(*PurePosixPath(CAPTION_DATASET_ROLE).parts)
    require(dataset_root.resolve(strict=True) == expected_root.resolve(strict=True),
            "caption dataset root is not the canonical workspace role")
    require_safe_output_path(dataset_root, workspace, "caption dataset root")
    require(dataset_root.is_dir() and not dataset_root.is_symlink(),
            "caption dataset root is missing or symlinked")
    left_root = dataset_root / "left"
    right_root = dataset_root / "right"
    require_exact_entries(dataset_root, {"left", "right"}, "caption dataset root")
    for label, root in (("caption dataset left", left_root), ("caption dataset right", right_root)):
        require_safe_output_path(root, workspace, label)
        require(root.is_dir() and not root.is_symlink(), f"{label} is invalid")

    expected_left = {f"{stem}.mp4" for stem in ordered_stems}
    expected_right_payload = expected_left | {f"{stem}.txt" for stem in ordered_stems}
    require({item.name for item in left_root.iterdir()} == expected_left,
            "caption dataset left payload scope mismatch")
    observed_right = {item.name for item in right_root.iterdir()}
    expected_right = set(expected_right_payload)
    if allow_cache_namespace:
        expected_right.add("cache")
    require(observed_right == expected_right,
            "caption dataset right payload/reserved namespace scope mismatch")
    if allow_cache_namespace:
        cache_parent = right_root / "cache"
        require(cache_parent.is_dir() and not cache_parent.is_symlink(),
                "reserved cache parent is missing or symlinked")
        require({item.name for item in cache_parent.iterdir()} == {"wan_stereo"},
                "reserved cache parent contains an unexpected namespace")

    canonical_root = workspace / Path(*PurePosixPath(CANONICAL_ROLE).parts)
    require_safe_output_path(canonical_root, workspace, "canonical source root")
    require(canonical_root.is_dir() and not canonical_root.is_symlink(),
            "canonical source root is invalid")

    captions: dict[str, str] = {}
    source_identities: list[dict[str, Any]] = []
    view_identities: list[dict[str, Any]] = []
    payload_rows: list[dict[str, Any]] = []
    watched_paths: dict[str, Path] = {}
    mapping: list[dict[str, Any]] = []
    for stem in ordered_stems:
        relationships: dict[str, bool] = {}
        stem_view_media: dict[str, dict[str, Any]] = {}
        for eye in ("left", "right"):
            canonical_view = canonical_root / eye / f"{stem}.mp4"
            canonical_pair = canonical_root / "pairs" / stem / f"{eye}.mp4"
            dataset_media = dataset_root / eye / f"{stem}.mp4"
            for label, path in (
                (f"canonical {eye} flat view", canonical_view),
                (f"canonical {eye} pair", canonical_pair),
                (f"caption dataset {eye} media", dataset_media),
            ):
                require_safe_output_path(path, workspace, label)
                require(path.is_file() and not path.is_symlink(), f"{label} is invalid")
            require(os.path.samefile(canonical_view, canonical_pair),
                    f"canonical {eye} flat/pair hardlink relation failed: {stem}")
            require(os.path.samefile(dataset_media, canonical_view),
                    f"caption dataset {eye} is not hardlinked to canonical media: {stem}")
            flat_identity = stable_file_identity(
                canonical_view, canonical_view.relative_to(workspace).as_posix()
            )
            require(os.path.samefile(canonical_view, canonical_pair)
                    and os.path.samefile(dataset_media, canonical_view),
                    f"canonical/view {eye} hardlink relation changed while hashing: {stem}")
            pair_identity = {
                "role": canonical_pair.relative_to(workspace).as_posix(),
                "size": canonical_pair.stat().st_size,
                "sha256": flat_identity["sha256"],
            }
            view_identity = {
                "role": dataset_media.relative_to(workspace).as_posix(),
                "size": dataset_media.stat().st_size,
                "sha256": flat_identity["sha256"],
            }
            view_identity["samefile_as_canonical"] = True
            require(identity_core(flat_identity)[1:] == identity_core(pair_identity)[1:]
                    == identity_core(view_identity)[1:],
                    f"canonical/view {eye} identity mismatch: {stem}")
            source_identities.extend((flat_identity, pair_identity))
            view_identities.append(view_identity)
            stem_view_media[eye] = view_identity
            relationships[f"{eye}_canonical_pair_samefile"] = True
            relationships[f"{eye}_dataset_samefile"] = True

        caption_view = right_root / f"{stem}.txt"
        require_safe_output_path(caption_view, workspace, "caption dataset text")
        require(caption_view.is_file() and not caption_view.is_symlink(),
                f"caption dataset text is invalid: {stem}")
        view_identity = stable_file_identity(
            caption_view, caption_view.relative_to(workspace).as_posix()
        )
        caption_payload = read_stable_bytes(caption_view)
        require(
            view_identity["size"] == len(caption_payload)
            and view_identity["sha256"] == hashlib.sha256(caption_payload).hexdigest(),
            f"caption view changed between identity/content reads: {stem}",
        )
        try:
            decoded_caption = caption_payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise CacheContractError(f"caption is not UTF-8: {stem}") from error
        require(decoded_caption.endswith("\n") and bool(decoded_caption[:-1])
                and "\n" not in decoded_caption[:-1],
                f"caption must be exactly one non-empty newline-terminated line: {stem}")
        caption = decoded_caption[:-1]
        view_identity["text_sha256"] = hashlib.sha256(caption.encode("utf-8")).hexdigest()
        captions[stem] = caption
        view_identities.append(view_identity)
        mapping.append({"stem": stem, **relationships})
        payload_rows.append(
            {
                "stem": stem,
                "left_mp4": stem_view_media["left"],
                "right_mp4": stem_view_media["right"],
                "right_txt": view_identity,
            }
        )

    view_identities.sort(key=lambda item: item["role"])
    source_identities.sort(key=lambda item: item["role"])
    contract = {
        "root_role": CAPTION_DATASET_ROLE,
        "left_root_role": f"{CAPTION_DATASET_ROLE}/left",
        "right_root_role": f"{CAPTION_DATASET_ROLE}/right",
        "accepted_stem_count": len(ordered_stems),
        "left_mp4_count": len(ordered_stems),
        "right_mp4_count": len(ordered_stems),
        "right_txt_count": len(ordered_stems),
        "payload_tree_sha256": hashlib.sha256(
            (
                json.dumps(
                    payload_rows,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode("utf-8")
        ).hexdigest(),
        "canonical_hardlinks_samefile_verified": True,
        "top_level_payload_scope_only": True,
        "permitted_downstream_child_role": f"{CAPTION_DATASET_ROLE}/right/cache",
        "permitted_cache_namespace_role": f"{CAPTION_DATASET_ROLE}/right/cache/wan_stereo",
        "cache_contents_in_caption_seal": False,
    }
    require(not contains_absolute_machine_path(contract),
            "caption dataset view contract is not portable")
    return {
        "contract": contract,
        "captions": captions,
        "source_identities": source_identities,
        "view_identities": view_identities,
        "hardlink_mapping": mapping,
        "payload_rows": payload_rows,
        "watched_paths": watched_paths,
        "left_root": left_root.resolve(strict=True),
        "right_root": right_root.resolve(strict=True),
    }


def portable_role(value: Any, field: str) -> str:
    require(isinstance(value, str) and value and "\\" not in value and "\0" not in value,
            f"invalid portable role for {field}")
    role = PurePosixPath(value)
    require(not role.is_absolute() and ".." not in role.parts and value not in {".", ".."},
            f"non-portable role for {field}")
    return value


def contains_absolute_machine_path(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            contains_absolute_machine_path(key) or contains_absolute_machine_path(child)
            for key, child in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(contains_absolute_machine_path(child) for child in value)
    if not isinstance(value, str):
        return False
    return (
        value.startswith(("/", "\\", "file://"))
        or re.match(r"^[A-Za-z]:[\\/]", value) is not None
    )


def manifest_fingerprint(path: Path) -> str:
    """Match diffusion-pipe's sample_manifest_fingerprint byte-for-byte."""

    digest = hashlib.sha256()
    digest.update(str(path).encode("utf-8"))
    digest.update(read_stable_bytes(path))
    return digest.hexdigest()[:16]


def exact_caption_list(value: Any, expected: str, context: str) -> None:
    require(
        isinstance(value, (list, tuple)) and len(value) == 1,
        f"{context}: caption must contain exactly one string",
    )
    require(value[0] == expected, f"{context}: cached caption differs from input TXT")


def require_exact_entries(path: Path, names: set[str], context: str) -> None:
    require(path.is_dir() and not path.is_symlink(), f"{context}: directory is invalid")
    observed = {item.name for item in path.iterdir()}
    require(observed == names, f"{context}: unexpected or missing entries: {sorted(observed ^ names)}")


def validate_grouped_metadata(
    path: Path,
    *,
    cache_root: Path,
    right_root: Path,
    left_root: Path,
    ordered_stems: list[str],
    captions: dict[str, str],
) -> dict[str, Any]:
    rows = load_arrow_rows(path, cache_root, "grouped_metadata")
    return validate_mapped_metadata_rows(
        rows,
        role="grouped_metadata",
        right_root=right_root,
        left_root=left_root,
        ordered_stems=ordered_stems,
        captions=captions,
    )


def validate_mapped_metadata_rows(
    rows: list[dict[str, Any]],
    *,
    role: str,
    right_root: Path,
    left_root: Path,
    ordered_stems: list[str],
    captions: dict[str, str],
) -> dict[str, Any]:
    expected = set(ordered_stems)
    require(len(rows) == len(ordered_stems), f"{role} row count mismatch")
    required_columns = {
        "image_spec",
        "mask_file",
        "caption",
        "ar_bucket",
        "size_bucket",
        "is_video",
        "control_file",
        "domain_label",
    }
    require(rows and set(rows[0]) == required_columns,
            f"{role} exact column contract mismatch")
    seen: list[str] = []
    for index, row in enumerate(rows):
        context = f"{role}[{index}]"
        require(set(row) == required_columns, f"{context}: exact column contract mismatch")
        right = parse_image_spec(row.get("image_spec"), context)
        assert right is not None
        stem = validate_media_path(right, right_root, expected, context)
        control = row.get("control_file")
        require(isinstance(control, str) and control, f"{context}: control_file is missing")
        left_stem = validate_media_path(Path(control), left_root, expected, context)
        require(left_stem == stem, f"{context}: left/right stem mismatch")
        size_bucket = row.get("size_bucket")
        require(isinstance(size_bucket, (list, tuple)) and list(size_bucket) == BUCKET,
                f"{context}: size bucket mismatch")
        require(row.get("is_video") is True, f"{context}: is_video is not true")
        require(scalar_int(row.get("domain_label"), context) == 0,
                f"{context}: domain_label is not parallel/0")
        require(row.get("mask_file") is None, f"{context}: mask_file is not null")
        exact_caption_list(row.get("caption"), captions[stem], context)
        seen.append(stem)
    require(len(set(seen)) == len(ordered_stems) and set(seen) == expected,
            f"{role} scope is not exactly the shard scope")
    return {
        "row_count": len(rows),
        "columns": sorted(set(rows[0])),
        "unique_stem_count": len(set(seen)),
    }


def validate_metadata_intermediate(
    path: Path,
    *,
    cache_root: Path,
    right_root: Path,
    left_root: Path,
    ordered_stems: list[str],
) -> dict[str, Any]:
    rows = load_arrow_rows(path, cache_root, "metadata_intermediate")
    expected = set(ordered_stems)
    required_columns = {
        "image_spec",
        "caption_file",
        "mask_file",
        "control_file",
        "domain_label",
    }
    require(len(rows) == len(ordered_stems), "metadata_intermediate row count mismatch")
    require(rows and set(rows[0]) == required_columns,
            "metadata_intermediate exact column contract mismatch")
    seen: list[str] = []
    for index, row in enumerate(rows):
        context = f"metadata_intermediate[{index}]"
        require(set(row) == required_columns, f"{context}: exact column contract mismatch")
        right = parse_image_spec(row.get("image_spec"), context)
        assert right is not None
        stem = validate_media_path(right, right_root, expected, context)
        caption_file = row.get("caption_file")
        require(isinstance(caption_file, str) and caption_file,
                f"{context}: caption_file is missing")
        caption_path = Path(caption_file)
        require(caption_path.is_file() and not caption_path.is_symlink(),
                f"{context}: caption_file is missing/symlinked")
        require(caption_path.parent.resolve() == right_root.resolve()
                and caption_path.name == f"{stem}.txt",
                f"{context}: caption_file differs from the sealed right view")
        control = row.get("control_file")
        require(isinstance(control, str) and control, f"{context}: control_file is missing")
        left_stem = validate_media_path(Path(control), left_root, expected, context)
        require(left_stem == stem, f"{context}: left/right stem mismatch")
        require(row.get("mask_file") is None, f"{context}: mask_file is not null")
        require(scalar_int(row.get("domain_label"), context) == 0,
                f"{context}: domain_label is not parallel/0")
        seen.append(stem)
    require(len(set(seen)) == len(ordered_stems) and set(seen) == expected,
            "metadata_intermediate scope is not exactly the shard scope")
    return {
        "row_count": len(rows),
        "columns": sorted(required_columns),
        "unique_stem_count": len(set(seen)),
    }


def validate_iteration_order(
    path: Path,
    *,
    cache_root: Path,
    right_root: Path,
    ordered_stems: list[str],
    captions: dict[str, str],
) -> tuple[dict[str, Any], dict[int, str]]:
    rows = load_arrow_rows(path, cache_root, "iteration_order")
    expected = set(ordered_stems)
    require(len(rows) == len(ordered_stems), "iteration-order row count mismatch")
    required_columns = {"image_spec", "latents_idx", "caption", "caption_number"}
    require(rows and required_columns <= set(rows[0]), "iteration-order columns are incomplete")
    mapping: dict[int, str] = {}
    seen: list[str] = []
    for index, row in enumerate(rows):
        context = f"iteration_order[{index}]"
        require(required_columns <= set(row), f"{context}: columns are incomplete")
        right = parse_image_spec(row.get("image_spec"), context)
        assert right is not None
        stem = validate_media_path(right, right_root, expected, context)
        latent_index = scalar_int(row.get("latents_idx"), context)
        require(latent_index not in mapping, f"{context}: duplicate latents_idx")
        mapping[latent_index] = stem
        require(scalar_int(row.get("caption_number"), context) == 0,
                f"{context}: caption_number is not zero")
        require(row.get("caption") == captions[stem], f"{context}: caption mismatch")
        seen.append(stem)
    require(sorted(mapping) == list(range(len(ordered_stems))),
            "iteration-order latents_idx is not contiguous from zero")
    require(len(set(seen)) == len(ordered_stems) and set(seen) == expected,
            "iteration-order scope is not exactly the shard scope")
    return (
        {
            "row_count": len(rows),
            "columns": sorted(set(rows[0])),
            "unique_stem_count": len(set(seen)),
        },
        mapping,
    )


def validate_latent_cache(
    path: Path,
    *,
    cache_root: Path,
    right_root: Path,
    ordered_stems: list[str],
    captions: dict[str, str],
    latent_index_to_stem: dict[int, str],
) -> dict[str, Any]:
    import torch

    expected = set(ordered_stems)
    expected_keys = {
        "latents",
        "stereo_condition",
        "image_spec",
        "mask",
        "caption",
        "domain_label",
    }
    with ReadOnlyTorchCache(path, "latents", cache_root) as cache:
        require(len(cache) == len(ordered_stems), "latent cache row count mismatch")
        seen: list[str] = []
        for index in range(len(cache)):
            context = f"latents[{index}]"
            row = cache.read(index)
            require(isinstance(row, dict) and set(row) == expected_keys,
                    f"{context}: exact key contract mismatch")
            media = parse_image_spec(row["image_spec"], context)
            assert media is not None
            stem = validate_media_path(media, right_root, expected, context)
            require(latent_index_to_stem.get(index) == stem,
                    f"{context}: iteration-order mapping mismatch")
            validate_tensor(row["latents"], LATENT_SHAPE, torch.bfloat16, f"{context}.latents")
            validate_tensor(
                row["stereo_condition"], LATENT_SHAPE, torch.bfloat16,
                f"{context}.stereo_condition",
            )
            require(row["mask"] is None, f"{context}: mask is not null")
            exact_caption_list(row["caption"], captions[stem], context)
            require(scalar_int(row["domain_label"], context) == 0,
                    f"{context}: domain_label is not parallel/0")
            seen.append(stem)
        require(len(set(seen)) == len(ordered_stems) and set(seen) == expected,
                "latent cache scope is not exactly the shard scope")
        description = cache.describe()
    return {
        **description,
        "keys": sorted(expected_keys),
        "latents_shape": list(LATENT_SHAPE),
        "stereo_condition_shape": list(LATENT_SHAPE),
        "dtype": str(torch.bfloat16),
        "all_tensors_finite": True,
        "domain_label": 0,
    }


def validate_text_cache(
    path: Path,
    *,
    cache_root: Path,
    right_root: Path,
    ordered_stems: list[str],
) -> tuple[dict[str, Any], dict[int, str]]:
    import torch

    expected = set(ordered_stems)
    expected_keys = {"text_embeddings", "seq_lens", "image_spec"}
    mapping: dict[int, str] = {}
    lengths: list[int] = []
    with ReadOnlyTorchCache(path, "text_embeddings", cache_root) as cache:
        require(len(cache) == len(ordered_stems), "text cache row count mismatch")
        for index in range(len(cache)):
            context = f"text_embeddings[{index}]"
            row = cache.read(index)
            require(isinstance(row, dict) and set(row) == expected_keys,
                    f"{context}: exact key contract mismatch")
            media = parse_image_spec(row["image_spec"], context)
            assert media is not None
            stem = validate_media_path(media, right_root, expected, context)
            require(stem not in mapping.values(), f"{context}: duplicate media stem")
            mapping[index] = stem
            validate_tensor(
                row["text_embeddings"], TEXT_SHAPE, torch.bfloat16,
                f"{context}.text_embeddings",
            )
            seq_lens = row["seq_lens"]
            require(torch.is_tensor(seq_lens) and seq_lens.dtype == torch.int64,
                    f"{context}: seq_lens dtype mismatch")
            require(seq_lens.ndim == 0 and seq_lens.device.type == "cpu",
                    f"{context}: seq_lens is not a CPU scalar")
            length = int(seq_lens.item())
            require(1 <= length <= TEXT_SHAPE[0], f"{context}: seq_lens out of range")
            lengths.append(length)
        require(set(mapping.values()) == expected, "text cache scope is not exactly the shard scope")
        description = cache.describe()
    return (
        {
            **description,
            "keys": sorted(expected_keys),
            "text_embeddings_shape": list(TEXT_SHAPE),
            "embedding_dtype": str(torch.bfloat16),
            "seq_lens_dtype": str(torch.int64),
            "seq_lens_min": min(lengths),
            "seq_lens_max": max(lengths),
            "all_tensors_finite": True,
        },
        mapping,
    )


def validate_unconditional_text_cache(path: Path, cache_root: Path) -> dict[str, Any]:
    import torch

    expected_keys = {"text_embeddings", "seq_lens", "image_spec"}
    with ReadOnlyTorchCache(path, "unconditional_text_embeddings", cache_root) as cache:
        require(len(cache) == 1, "unconditional text cache must contain exactly one row")
        row = cache.read(0)
        require(isinstance(row, dict) and set(row) == expected_keys,
                "unconditional text cache exact key contract mismatch")
        require(parse_image_spec(row["image_spec"], "unconditional_text", allow_empty=True) is None,
                "unconditional text image_spec is not empty")
        validate_tensor(
            row["text_embeddings"], TEXT_SHAPE, torch.bfloat16,
            "unconditional_text.text_embeddings",
        )
        seq_lens = row["seq_lens"]
        require(torch.is_tensor(seq_lens) and seq_lens.dtype == torch.int64,
                "unconditional seq_lens dtype mismatch")
        require(seq_lens.ndim == 0 and seq_lens.device.type == "cpu",
                "unconditional seq_lens is not a CPU scalar")
        length = int(seq_lens.item())
        require(1 <= length <= TEXT_SHAPE[0], "unconditional seq_lens is out of range")
        description = cache.describe()
    return {
        **description,
        "keys": sorted(expected_keys),
        "text_embeddings_shape": list(TEXT_SHAPE),
        "embedding_dtype": str(torch.bfloat16),
        "seq_lens_dtype": str(torch.int64),
        "seq_lens": length,
        "all_tensors_finite": True,
    }


def audit_cache(
    *,
    cache_root: Path,
    right_root: Path,
    left_root: Path,
    caption_manifest: Path,
    ordered_stems: list[str],
    captions: dict[str, str],
) -> dict[str, Any]:
    require(cache_root.is_dir() and not cache_root.is_symlink(), "cache root is missing or symlinked")
    metadata_root = cache_root / "metadata"
    bucket_root = cache_root / "cache_832x480x81"
    unconditional_root = cache_root / "uncond_text_embeddings_1"
    require_exact_entries(
        cache_root,
        {
            CACHE_RESERVATION_FILE,
            "metadata",
            "cache_832x480x81",
            "uncond_text_embeddings_1",
        },
        "cache root",
    )
    reservation, reservation_sha256 = read_json_snapshot(
        cache_root / CACHE_RESERVATION_FILE
    )
    require(
        set(reservation)
        == {
            "schema_version",
            "status",
            "stage",
            "pipeline_release",
            "release_id",
            "shard_id",
            "worker_id",
            "attempt_id",
            "contract_hash",
            "fresh_root_created_by_controller",
        },
        "cache reservation marker exact field contract mismatch",
    )
    require(reservation.get("schema_version") == 1
            and reservation.get("status") == "reserved"
            and reservation.get("stage") == STAGE
            and reservation.get("fresh_root_created_by_controller") is True,
            "cache reservation marker identity is invalid")
    for field in ("pipeline_release", "release_id", "shard_id", "worker_id"):
        validate_identifier(reservation.get(field), f"cache reservation.{field}")
    attempt_id = reservation.get("attempt_id")
    require(isinstance(attempt_id, str) and re.fullmatch(r"[0-9a-f]{32}", attempt_id) is not None,
            "cache reservation attempt_id is invalid")
    require(isinstance(reservation.get("contract_hash"), str)
            and re.fullmatch(r"[0-9a-f]{64}", reservation["contract_hash"]) is not None,
            "cache reservation contract_hash is invalid")
    grouping_path = metadata_root / "grouping_keys.json"
    grouped_path = metadata_root / "grouped_metadata_832x480x81"
    require_exact_entries(
        metadata_root,
        {
            "grouping_keys.json",
            "metadata_intermediate",
            "metadata.arrow",
            "grouped_metadata_832x480x81",
        },
        "cache metadata root",
    )
    grouping_keys = json.loads(read_stable_bytes(grouping_path).decode("utf-8"))
    require(grouping_keys == [BUCKET], "cache grouping keys are not exactly 832x480x81")

    fingerprint = manifest_fingerprint(caption_manifest)
    iteration_name = f"iteration_order_subset_{fingerprint}"
    require_exact_entries(
        bucket_root,
        {iteration_name, "latents", "text_embeddings_1"},
        "cache bucket root",
    )
    intermediate = validate_metadata_intermediate(
        metadata_root / "metadata_intermediate",
        cache_root=cache_root,
        right_root=right_root,
        left_root=left_root,
        ordered_stems=ordered_stems,
    )
    ungrouped = validate_mapped_metadata_rows(
        load_arrow_file_rows(metadata_root / "metadata.arrow", cache_root, "metadata.arrow"),
        role="metadata.arrow",
        right_root=right_root,
        left_root=left_root,
        ordered_stems=ordered_stems,
        captions=captions,
    )
    grouped = validate_grouped_metadata(
        grouped_path,
        cache_root=cache_root,
        right_root=right_root,
        left_root=left_root,
        ordered_stems=ordered_stems,
        captions=captions,
    )
    iteration, latent_mapping = validate_iteration_order(
        bucket_root / iteration_name,
        cache_root=cache_root,
        right_root=right_root,
        ordered_stems=ordered_stems,
        captions=captions,
    )
    latents = validate_latent_cache(
        bucket_root / "latents",
        cache_root=cache_root,
        right_root=right_root,
        ordered_stems=ordered_stems,
        captions=captions,
        latent_index_to_stem=latent_mapping,
    )
    text_embeddings, text_mapping = validate_text_cache(
        bucket_root / "text_embeddings_1",
        cache_root=cache_root,
        right_root=right_root,
        ordered_stems=ordered_stems,
    )
    unconditional = validate_unconditional_text_cache(unconditional_root, cache_root)
    latent_inverse = {stem: index for index, stem in latent_mapping.items()}
    text_inverse = {stem: index for index, stem in text_mapping.items()}
    stem_index_mapping = [
        {
            "shard_order_index": index,
            "stem": stem,
            "latent_index": latent_inverse[stem],
            "text_index": text_inverse[stem],
        }
        for index, stem in enumerate(ordered_stems)
    ]
    return {
        "schema_version": 1,
        "status": "pass",
        "cache_namespace": "wan_stereo",
        "model_identity": "wan_stereo_dual",
        "bucket": BUCKET,
        "expected_count": len(ordered_stems),
        "reservation": {
            "payload": reservation,
            "sha256": reservation_sha256,
        },
        "grouping_keys": grouping_keys,
        "sample_manifest_fingerprint": fingerprint,
        "metadata_intermediate": intermediate,
        "metadata_arrow": ungrouped,
        "grouped_metadata": grouped,
        "iteration_order": iteration,
        "latents": latents,
        "text_embeddings": text_embeddings,
        "unconditional_text_embeddings": unconditional,
        "stem_index_mapping": stem_index_mapping,
    }


def load_toml_snapshot(path: Path, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = read_stable_bytes(path)
    try:
        parsed = tomllib.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise CacheContractError(f"invalid TOML for {role}") from error
    require(isinstance(parsed, dict), f"{role}: TOML root is not a table")
    return parsed, {
        "role": role,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def workspace_identity(
    bundle: dict[str, Any], release_id: str, shard_id: str, plan_identity: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
        **plan_identity,
    }


def require_absolute_config_path(value: Any, field: str) -> Path:
    require(isinstance(value, str) and value, f"{field}: path is missing")
    path = Path(value)
    require(path.is_absolute(), f"{field}: path must be absolute")
    return path


SIMPLE_TOML_ASSIGNMENT = re.compile(
    r"^(?P<indent>\s*)(?P<key>[A-Za-z0-9_-]+)(?P<separator>\s*=\s*)"
    r"(?P<value>'[^'\r\n]*'|\"[^\"\r\n]*\")(?P<suffix>\s*(?:#.*)?)$"
)
TOML_TABLE_HEADER = re.compile(r"^\s*\[\[?(?P<table>[A-Za-z0-9_.-]+)\]?\]\s*(?:#.*)?$")


def rewrite_toml_string_fields(
    payload: bytes,
    replacements: dict[tuple[str, str], str],
    *,
    role: str,
) -> bytes:
    """Rewrite exact simple-string assignments while preserving all other text."""

    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CacheContractError(f"{role}: template is not UTF-8") from error
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    had_final_newline = normalized.endswith("\n")
    lines = normalized.splitlines()
    table = ""
    replaced: set[tuple[str, str]] = set()
    output: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        header = TOML_TABLE_HEADER.fullmatch(line)
        if header is not None:
            table = header.group("table")
            output.append(line)
            continue
        assignment = SIMPLE_TOML_ASSIGNMENT.fullmatch(line)
        target = (table, assignment.group("key")) if assignment is not None else None
        if target not in replacements:
            output.append(line)
            continue
        require(target not in replaced,
                f"{role}: duplicate render target {target} at line {line_number}")
        rendered_value = json.dumps(replacements[target], ensure_ascii=False)
        output.append(
            f"{assignment.group('indent')}{assignment.group('key')}"
            f"{assignment.group('separator')}{rendered_value}{assignment.group('suffix')}"
        )
        replaced.add(target)
    missing = set(replacements) - replaced
    require(not missing, f"{role}: missing simple-string render targets: {sorted(missing)}")
    rendered = "\n".join(output) + ("\n" if had_final_newline else "")
    return rendered.encode("utf-8")


def render_cache_configs(
    *,
    dataset_template_path: Path,
    train_template_path: Path,
    dataset_config_path: Path,
    train_config_path: Path,
    caption_manifest: Path,
    caption_dataset_root: Path,
    workspace: Path,
    model_root: Path,
    shard_id: str,
) -> dict[str, Any]:
    """Render immutable per-shard TOMLs with a six-field semantic whitelist."""

    expected_root = workspace / "configs" / STAGE / shard_id
    require(dataset_config_path.is_absolute() and train_config_path.is_absolute(),
            "rendered config destinations must be absolute")
    require(dataset_config_path.resolve(strict=False) == (expected_root / "dataset.toml").resolve(strict=False),
            "rendered dataset config must use the deterministic per-shard role")
    require(train_config_path.resolve(strict=False) == (expected_root / "train.toml").resolve(strict=False),
            "rendered train config must use the deterministic per-shard role")
    for label, path in (
        ("rendered dataset config", dataset_config_path),
        ("rendered train config", train_config_path),
    ):
        require_safe_output_path(path, workspace, label)
        require(not path.is_symlink(), f"{label} may not be a symlink")

    dataset_template_payload = read_stable_bytes(dataset_template_path)
    train_template_payload = read_stable_bytes(train_template_path)
    dataset_template_identity = stable_file_identity(
        dataset_template_path, "config_template:dataset.toml"
    )
    train_template_identity = stable_file_identity(
        train_template_path, "config_template:train.toml"
    )
    require(
        dataset_template_identity["sha256"]
        == hashlib.sha256(dataset_template_payload).hexdigest(),
        "dataset template changed between content and identity reads",
    )
    require(
        train_template_identity["sha256"]
        == hashlib.sha256(train_template_payload).hexdigest(),
        "train template changed between content and identity reads",
    )
    try:
        dataset_template = tomllib.loads(dataset_template_payload.decode("utf-8"))
        train_template = tomllib.loads(train_template_payload.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise CacheContractError("invalid frozen v4 cache config template") from error
    reject_forbidden_config(dataset_template, "dataset_template")
    reject_forbidden_config(train_template, "train_template")
    require(dataset_template.get("size_buckets") == [BUCKET],
            "dataset template is not the frozen 832x480x81 profile")
    require(dataset_template.get("num_repeats", 1) == 1,
            "dataset template top-level num_repeats must be one")
    template_directories = dataset_template.get("directory")
    require(isinstance(template_directories, list) and len(template_directories) == 1,
            "cache dataset template must contain one parallel directory")
    template_directory = template_directories[0]
    require(isinstance(template_directory, dict)
            and template_directory.get("domain_label") == "parallel"
            and template_directory.get("num_repeats", 1) == 1,
            "cache dataset template directory is not the frozen parallel profile")
    template_model = train_template.get("model")
    require(isinstance(template_model, dict)
            and template_model.get("type") == "wan_stereo_dual"
            and template_model.get("dtype") == "bfloat16"
            and template_model.get("transformer_dtype") == "bfloat16"
            and template_model.get("cache_text_embeddings") is True
            and template_model.get("domain_label") == "parallel",
            "train template is not the frozen v4 BF16 dual profile")
    require(train_template.get("gradient_accumulation_steps") == 16,
            "train template must retain v4 832 GA16")
    optimizer = train_template.get("optimizer")
    require(isinstance(optimizer, dict) and optimizer.get("type") == "AdamW",
            "train template must retain standard AdamW")

    output_dir = workspace / "runtime" / STAGE / shard_id
    dataset_replacements = {
        ("directory", "path"): (caption_dataset_root / "right").resolve(strict=True).as_posix(),
        ("directory", "control_path"): (caption_dataset_root / "left").resolve(strict=True).as_posix(),
        ("directory", "sample_manifest"): caption_manifest.resolve(strict=True).as_posix(),
    }
    train_replacements = {
        ("", "output_dir"): output_dir.resolve(strict=False).as_posix(),
        ("", "dataset"): dataset_config_path.resolve(strict=False).as_posix(),
        ("model", "ckpt_path"): model_root.resolve(strict=True).as_posix(),
    }
    dataset_rendered = rewrite_toml_string_fields(
        dataset_template_payload, dataset_replacements, role="dataset template"
    )
    train_rendered = rewrite_toml_string_fields(
        train_template_payload, train_replacements, role="train template"
    )
    try:
        observed_dataset = tomllib.loads(dataset_rendered.decode("utf-8"))
        observed_train = tomllib.loads(train_rendered.decode("utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise CacheContractError("rendered cache config is invalid TOML") from error

    expected_dataset = copy.deepcopy(dataset_template)
    expected_dataset["directory"][0]["path"] = dataset_replacements[("directory", "path")]
    expected_dataset["directory"][0]["control_path"] = dataset_replacements[("directory", "control_path")]
    expected_dataset["directory"][0]["sample_manifest"] = dataset_replacements[("directory", "sample_manifest")]
    expected_train = copy.deepcopy(train_template)
    expected_train["output_dir"] = train_replacements[("", "output_dir")]
    expected_train["dataset"] = train_replacements[("", "dataset")]
    expected_train["model"]["ckpt_path"] = train_replacements[("model", "ckpt_path")]
    require(observed_dataset == expected_dataset,
            "rendered dataset config changed a non-whitelisted semantic field")
    require(observed_train == expected_train,
            "rendered train config changed a non-whitelisted semantic field")

    for label, path, payload in (
        ("rendered dataset config", dataset_config_path, dataset_rendered),
        ("rendered train config", train_config_path, train_rendered),
    ):
        if path.exists() or path.is_symlink():
            require(path.is_file() and not path.is_symlink(), f"{label} is invalid")
            require(read_stable_bytes(path) == payload,
                    f"{label} already exists with different immutable content")
    atomic_publish_text(dataset_config_path, dataset_rendered.decode("utf-8"), allow_identical=True)
    atomic_publish_text(train_config_path, train_rendered.decode("utf-8"), allow_identical=True)
    rendered_dataset_identity = stable_file_identity(dataset_config_path, "config:dataset.toml")
    rendered_train_identity = stable_file_identity(train_config_path, "config:train.toml")
    return {
        "schema_version": 1,
        "mode": "frozen_v4_template_whitelist",
        "templates": [dataset_template_identity, train_template_identity],
        "rendered": [rendered_dataset_identity, rendered_train_identity],
        "changed_fields": [
            "dataset.directory[0].path",
            "dataset.directory[0].control_path",
            "dataset.directory[0].sample_manifest",
            "train.output_dir",
            "train.dataset",
            "train.model.ckpt_path",
        ],
        "non_whitelisted_semantic_changes": 0,
        "immutable_no_replace": True,
    }


def validate_configs(
    *,
    dataset_config_path: Path,
    train_config_path: Path,
    caption_manifest: Path,
    caption_dataset_root: Path,
    workspace: Path,
    model_root: Path,
) -> dict[str, Any]:
    dataset_config, dataset_identity = load_toml_snapshot(
        dataset_config_path, "config:dataset.toml"
    )
    train_config, train_identity = load_toml_snapshot(train_config_path, "config:train.toml")
    reject_forbidden_config(dataset_config, "dataset_config")
    reject_forbidden_config(train_config, "train_config")
    require(dataset_config.get("size_buckets") == [BUCKET],
            "dataset config must contain only the 832x480x81 bucket")
    require(dataset_config.get("num_repeats", 1) == 1,
            "dataset top-level num_repeats must be one")
    directories = dataset_config.get("directory")
    require(isinstance(directories, list) and len(directories) == 1,
            "dataset config must contain exactly one directory")
    directory = directories[0]
    require(isinstance(directory, dict), "dataset directory entry is invalid")
    require(directory.get("domain_label") == "parallel",
            "dataset directory domain_label must be parallel")
    require(directory.get("num_repeats", 1) == 1,
            "dataset directory num_repeats must be one")
    right_raw = require_absolute_config_path(directory.get("path"), "directory.path")
    left_raw = require_absolute_config_path(directory.get("control_path"), "directory.control_path")
    manifest_raw = require_absolute_config_path(
        directory.get("sample_manifest"), "directory.sample_manifest"
    )
    require(manifest_raw.resolve(strict=True) == caption_manifest.resolve(strict=True),
            "dataset sample_manifest differs from the supplied caption manifest")
    require(right_raw.resolve(strict=True) == (caption_dataset_root / "right").resolve(strict=True),
            "dataset directory.path differs from the sealed caption dataset view")
    require(left_raw.resolve(strict=True) == (caption_dataset_root / "left").resolve(strict=True),
            "dataset directory.control_path differs from the sealed caption dataset view")
    for label, raw_root in (("right dataset root", right_raw), ("left dataset root", left_raw)):
        require_safe_output_path(raw_root, workspace, label)
        require(raw_root.is_dir() and not raw_root.is_symlink(), f"{label} is invalid")
    right_root = right_raw.resolve(strict=True)
    left_root = left_raw.resolve(strict=True)

    configured_dataset = require_absolute_config_path(train_config.get("dataset"), "train.dataset")
    require(configured_dataset.resolve(strict=True) == dataset_config_path.resolve(strict=True),
            "train config dataset path differs from supplied dataset config")
    output_dir = require_absolute_config_path(train_config.get("output_dir"), "train.output_dir")
    require_safe_output_path(output_dir, workspace, "train output directory")
    require(not output_dir.is_symlink(), "train output directory may not be a symlink")
    resume = train_config.get("resume_from_checkpoint")
    require(resume is False or resume is None,
            "cache-only train config may not resume from a checkpoint")
    require(not train_config.get("eval_datasets"),
            "cache-only train config may not add evaluation datasets")
    model = train_config.get("model")
    require(isinstance(model, dict), "train config has no model table")
    require(model.get("type") == "wan_stereo_dual",
            "train model type must be wan_stereo_dual")
    require(model.get("cache_text_embeddings") is True,
            "train model must explicitly enable cache_text_embeddings")
    require(model.get("domain_label") == "parallel",
            "train model domain_label must be parallel")
    require(model.get("dtype") == "bfloat16" and model.get("transformer_dtype") == "bfloat16",
            "train model cache dtype contract must be bfloat16")
    configured_model = require_absolute_config_path(model.get("ckpt_path"), "model.ckpt_path")
    require(configured_model.resolve(strict=True) == model_root.resolve(strict=True),
            "train model ckpt_path differs from supplied model root")
    caching_batch_size = train_config.get("caching_batch_size", 1)
    require(
        isinstance(caching_batch_size, int)
        and not isinstance(caching_batch_size, bool)
        and caching_batch_size > 0,
        "caching_batch_size must be a positive integer",
    )
    return {
        "dataset_config": dataset_config,
        "train_config": train_config,
        "dataset_identity": dataset_identity,
        "train_identity": train_identity,
        "right_root": right_root,
        "left_root": left_root,
        "configured_manifest": manifest_raw,
        "output_dir": output_dir.resolve(strict=False),
        "output_dir_role": portable_role(
            output_dir.resolve(strict=False).relative_to(workspace).as_posix(),
            "train output directory",
        ),
        "caching_batch_size": caching_batch_size,
    }


def controller_identities() -> list[dict[str, Any]]:
    paths = [
        Path(__file__).resolve(),
        MODULE_ROOT / "check_cache_gate_81f.py",
        MODULE_ROOT / "contract_utils.py",
        MODULE_ROOT / "state_store.py",
    ]
    return snapshot_declared_files(MODULE_ROOT, paths, "controller")


def build_cache_command(
    *,
    launcher_mode: str,
    launcher: Path,
    train_script: Path,
    train_config: Path,
) -> tuple[list[str], list[str]]:
    require(launcher_mode in {"direct", "deepspeed"}, "unsupported launcher mode")
    launcher_text = str(launcher.resolve(strict=True))
    script_text = str(train_script.resolve(strict=True))
    config_text = str(train_config.resolve(strict=True))
    if launcher_mode == "deepspeed":
        command = [
            launcher_text,
            "--num_gpus=1",
            script_text,
            "--deepspeed",
            "--config",
            config_text,
            "--cache_only",
        ]
        portable = [
            "<runtime:launcher>",
            "--num_gpus=1",
            "<code:train_script>",
            "--deepspeed",
            "--config",
            "<config:train.toml>",
            "--cache_only",
        ]
    else:
        command = [
            launcher_text,
            script_text,
            "--config",
            config_text,
            "--cache_only",
        ]
        portable = [
            "<runtime:launcher>",
            "<code:train_script>",
            "--config",
            "<config:train.toml>",
            "--cache_only",
        ]
    forbidden_tokens = {
        "--regenerate_cache",
        "--regenerate-cache",
        "--trust_cache",
        "--trust-cache",
        "--i_know_what_i_am_doing",
        "--dump_dataset",
        "--force",
        "--overwrite",
    }
    require(not (set(command) & forbidden_tokens), "constructed command contains a forbidden flag")
    return command, portable


def declared_path_map(
    root: Path, paths: list[Path], namespace: str
) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        resolved = path.resolve(strict=True)
        role = relative_role(resolved, root, namespace)
        require(role not in result, f"duplicate declared role: {role}")
        result[role] = resolved
    return result


def validate_cache_root_state(
    cache_root: Path, expected_cache_root: Path, workspace: Path, cache_mode: str
) -> None:
    require(cache_mode in {"fresh", "existing"}, "invalid cache validation mode")
    require(cache_root == expected_cache_root.resolve(strict=False),
            "cache root must be <right_root>/cache/wan_stereo")
    require_safe_output_path(cache_root, workspace, "dual cache root")
    if cache_mode == "fresh":
        require(not cache_root.exists() and not cache_root.is_symlink(),
                "cache root already exists; a fresh generation/workspace is required")
    else:
        require(cache_root.is_dir() and not cache_root.is_symlink(),
                "cache root is missing or symlinked")


def validate_caption_scope(
    shard_stems: list[str], caption_rows: list[dict[str, Any]], expected_clips: int
) -> dict[str, Any]:
    """Resolve the cache scope as the reviewed, accepted subset of a shard."""

    require(len(caption_rows) == expected_clips,
            "expected_clips must equal the caption manifest row count")
    accepted: list[str] = []
    for index, row in enumerate(caption_rows):
        require(set(row) == {"stem", "domain_label"},
                f"caption manifest row {index} has a non-canonical schema")
        stem = validate_identifier(row.get("stem"), f"caption_manifest[{index}].stem")
        require(row.get("domain_label") == "parallel",
                f"caption manifest row {index} has a non-parallel domain")
        accepted.append(stem)
    require(len(set(accepted)) == expected_clips,
            "caption manifest contains duplicate accepted stems")
    shard_set = set(shard_stems)
    require(set(accepted) <= shard_set,
            "caption manifest contains a stem outside the selected shard")
    accepted_set = set(accepted)
    require([stem for stem in shard_stems if stem in accepted_set] == accepted,
            "caption manifest is not an order-preserving accepted shard subset")
    selected_count = len(shard_stems)
    rejected_count = selected_count - expected_clips
    require(rejected_count >= 0, "accepted caption count exceeds selected shard count")
    return {
        "ordered_stems": accepted,
        "selected_count": selected_count,
        "accepted_count": expected_clips,
        "rejected_count": rejected_count,
        "unresolved_count": 0,
    }


def validate_caption_gate_contract(
    gate: dict[str, Any],
    *,
    expected_identity: dict[str, Any],
    scope: dict[str, Any],
) -> None:
    expected = {
        **expected_identity,
        "selected_count": scope["selected_count"],
        "accepted_count": scope["accepted_count"],
        "rejected_count": scope["rejected_count"],
        "unresolved_count": 0,
        "caption_count": scope["accepted_count"],
    }
    for field, value in expected.items():
        require(gate.get(field) == value, f"caption gate mismatch for {field}")
    require(
        gate["selected_count"] == gate["accepted_count"] + gate["rejected_count"],
        "caption gate selected_count is not accepted_count + rejected_count",
    )


def prepare_context(args: argparse.Namespace, *, cache_mode: str) -> dict[str, Any]:
    for name in (
        "regenerate_cache",
        "trust_cache",
        "delete_cache",
        "overwrite",
        "move",
        "cleanup",
        "upload",
        "sync",
        "force",
        "i_know_what_i_am_doing",
        "dump_dataset",
        "retry_failed",
    ):
        require(not bool(getattr(args, name, False)), f"forbidden option requested: {name}")
    require(cache_mode in {"fresh", "existing"}, "invalid cache validation mode")
    require(isinstance(args.expected_clips, int) and not isinstance(args.expected_clips, bool)
            and args.expected_clips > 0, "expected_clips must be positive")
    release_id = validate_identifier(args.release_id, "release_id")
    shard_id = validate_identifier(args.shard_id, "shard_id")
    worker_id = validate_identifier(getattr(args, "worker_id", "gate"), "worker_id")
    bundle = load_pipeline_bundle(args.pipeline_contract, args.official_sources_lock)
    cache_pipeline_contract = validate_cache_pipeline_contract(bundle["contract"])
    plan_identity = validate_release_plan(
        args.release_plan,
        args.shard_manifest,
        bundle["pipeline_release"],
        release_id,
        shard_id,
        bundle["contract_sha256"],
        bundle["official_lock_sha256"],
        bundle["contract"],
    )
    workspace = assert_run_workspace(args.workspace, bundle["protected_roots"])
    identity = workspace_identity(bundle, release_id, shard_id, plan_identity)
    if cache_mode == "fresh":
        bind_workspace_identity(workspace, identity)
    else:
        verify_workspace_identity(workspace, identity)

    shard_rows, shard_manifest_sha = read_jsonl_snapshot(args.shard_manifest)
    require(shard_manifest_sha == plan_identity["shard_manifest_sha256"],
            "shard manifest identity changed after release-plan validation")
    require(shard_rows, "shard manifest is empty")
    shard_stems = [
        validate_identifier(row.get("clip_id"), f"shard[{index}].clip_id")
        for index, row in enumerate(shard_rows)
    ]
    require(len(set(shard_stems)) == len(shard_stems),
            "shard manifest clip IDs are not unique")

    caption_rows, caption_manifest_sha = read_jsonl_snapshot(args.caption_manifest)
    caption_scope = validate_caption_scope(shard_stems, caption_rows, args.expected_clips)
    ordered_stems = caption_scope["ordered_stems"]

    caption_gate, caption_gate_sha = read_json_snapshot(args.caption_gate)
    expected_gate_identity = {
        "schema_version": 1,
        "status": "pass",
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "caption_manifest_sha256": caption_manifest_sha,
        "shard_manifest_sha256": plan_identity["shard_manifest_sha256"],
        "release_plan_sha256": plan_identity["release_plan_sha256"],
        "pipeline_contract_sha256": bundle["contract_sha256"],
        "official_sources_lock_sha256": bundle["official_lock_sha256"],
    }
    validate_caption_gate_contract(
        caption_gate, expected_identity=expected_gate_identity, scope=caption_scope
    )

    require(args.caption_dataset_root.is_absolute(), "caption dataset root must be absolute")
    require_safe_output_path(args.caption_dataset_root, workspace, "caption dataset root argument")
    caption_dataset_root = args.caption_dataset_root.resolve(strict=True)
    expected_caption_dataset_root = workspace / Path(
        *PurePosixPath(CAPTION_DATASET_ROLE).parts
    )
    require(caption_dataset_root == expected_caption_dataset_root.resolve(strict=True),
            "caption dataset root differs from the sealed caption-stage role")
    caption_dataset = audit_caption_dataset_view(
        workspace=workspace,
        dataset_root=caption_dataset_root,
        ordered_stems=ordered_stems,
        allow_cache_namespace=(cache_mode == "existing"),
    )
    require(caption_gate.get("dataset_view") == caption_dataset["contract"],
            "caption gate dataset_view seal differs from independent cache audit")

    code_root = args.code_root.resolve(strict=True)
    model_root = args.model_root.resolve(strict=True)
    require(code_root.is_dir() and not args.code_root.is_symlink(), "code root is invalid")
    require(model_root.is_dir() and not args.model_root.is_symlink(), "model root is invalid")
    deterministic_config_root = workspace / "configs" / STAGE / shard_id
    if args.dataset_config is None:
        args.dataset_config = (deterministic_config_root / "dataset.toml").resolve(strict=False)
    if args.train_config is None:
        args.train_config = (deterministic_config_root / "train.toml").resolve(strict=False)
    dataset_template = getattr(args, "dataset_template", None)
    train_template = getattr(args, "train_template", None)
    require((dataset_template is None) == (train_template is None),
            "dataset-template and train-template must be supplied together")
    if dataset_template is None:
        dataset_template = cache_pipeline_contract["dataset_template_path"]
        train_template = cache_pipeline_contract["train_template_path"]
    else:
        require(dataset_template.resolve(strict=True)
                == cache_pipeline_contract["dataset_template_path"],
                "dataset template differs from the pipeline-contract role")
        require(train_template.resolve(strict=True)
                == cache_pipeline_contract["train_template_path"],
                "train template differs from the pipeline-contract role")
    config_render = render_cache_configs(
        dataset_template_path=dataset_template,
        train_template_path=train_template,
        dataset_config_path=args.dataset_config,
        train_config_path=args.train_config,
        caption_manifest=args.caption_manifest,
        caption_dataset_root=caption_dataset_root,
        workspace=workspace,
        model_root=model_root,
        shard_id=shard_id,
    )
    template_identities = config_render["templates"]
    require(template_identities[0]
            == cache_pipeline_contract["dataset_template_identity"],
            "rendered dataset template identity differs from pipeline contract")
    require(template_identities[1]
            == cache_pipeline_contract["train_template_identity"],
            "rendered train template identity differs from pipeline contract")
    configs = validate_configs(
        dataset_config_path=args.dataset_config,
        train_config_path=args.train_config,
        caption_manifest=args.caption_manifest,
        caption_dataset_root=caption_dataset_root,
        workspace=workspace,
        model_root=model_root,
    )
    require(configs["right_root"] == caption_dataset["right_root"],
            "validated right dataset root differs from caption view audit")
    require(configs["left_root"] == caption_dataset["left_root"],
            "validated left dataset root differs from caption view audit")
    require(not configs["output_dir"].exists() and not configs["output_dir"].is_symlink(),
            "cache-only runtime output directory must remain absent")
    captions = caption_dataset["captions"]
    media_identities = caption_dataset["view_identities"]
    require(args.cache_root.is_absolute(), "cache root must be absolute")
    require_safe_output_path(args.cache_root, workspace, "dual cache root argument")
    cache_root = args.cache_root.resolve(strict=False)
    expected_cache_root = configs["right_root"] / "cache" / "wan_stereo"
    validate_cache_root_state(cache_root, expected_cache_root, workspace, cache_mode)

    code_paths = complete_tree_paths(code_root, "code_tree")
    model_paths = complete_tree_paths(model_root, "model_tree")
    validate_complete_tree_declarations(
        args.code_file,
        root=code_root,
        tree_paths=code_paths,
        namespace="code",
    )
    validate_complete_tree_declarations(
        args.model_file,
        root=model_root,
        tree_paths=model_paths,
        namespace="model",
    )
    code_identities = snapshot_complete_tree(code_root, "code_tree")
    model_identities = snapshot_complete_tree(model_root, "model_tree")
    train_script = args.train_script.resolve(strict=True)
    require(train_script in code_paths, "train script must be contained in the complete code tree")
    launcher = args.launcher.resolve(strict=True)
    require(launcher.is_file(), "launcher is not a regular file")
    launcher_identity = stable_file_identity(launcher, "runtime:launcher")
    environment, environment_summary = parse_environment(args.environment_json)
    environment_identity = stable_file_identity(args.environment_json, "config:environment.json")
    runtime_identity, runtime_python = collect_runtime_identity(
        launcher_mode=args.launcher_mode,
        launcher=launcher,
        environment=environment,
        cwd=code_root,
    )
    command, portable_argv = build_cache_command(
        launcher_mode=args.launcher_mode,
        launcher=launcher,
        train_script=train_script,
        train_config=args.train_config,
    )
    controllers = controller_identities()
    input_identities = {
        "pipeline_contract": stable_file_identity(
            args.pipeline_contract, "contract:pipeline_contract.toml"
        ),
        "official_sources_lock": stable_file_identity(
            args.official_sources_lock, "contract:official_sources.lock.json"
        ),
        "release_plan": stable_file_identity(args.release_plan, "upstream:release_plan.json"),
        "shard_manifest": stable_file_identity(
            args.shard_manifest, "upstream:shard_manifest.jsonl"
        ),
        "caption_manifest": stable_file_identity(
            args.caption_manifest, "upstream:caption_manifest.jsonl"
        ),
        "caption_gate": stable_file_identity(args.caption_gate, "upstream:caption_gate.json"),
        "dataset_config": configs["dataset_identity"],
        "train_config": configs["train_identity"],
        "environment_config": environment_identity,
    }
    expected_input_hashes = {
        "pipeline_contract": bundle["contract_sha256"],
        "official_sources_lock": bundle["official_lock_sha256"],
        "release_plan": plan_identity["release_plan_sha256"],
        "shard_manifest": shard_manifest_sha,
        "caption_manifest": caption_manifest_sha,
        "caption_gate": caption_gate_sha,
        "dataset_config": configs["dataset_identity"]["sha256"],
        "train_config": configs["train_identity"]["sha256"],
        "environment_config": environment_summary["environment_file_sha256"],
    }
    for name, expected_hash in expected_input_hashes.items():
        require(input_identities[name]["sha256"] == expected_hash,
                f"{name} changed between content and identity reads")
    execution = {
        "launcher_mode": args.launcher_mode,
        "portable_argv": portable_argv,
        "portable_argv_sha256": canonical_json_sha256(portable_argv),
        "launcher": launcher_identity,
        "environment": environment_summary,
        "runtime_identity": runtime_identity,
    }
    cache_role = cache_root.relative_to(workspace).as_posix()
    contract_material = {
        "schema_version": 1,
        "stage": STAGE,
        "pipeline_release": bundle["pipeline_release"],
        "release_id": release_id,
        "shard_id": shard_id,
        "expected_count": args.expected_clips,
        "selected_count": caption_scope["selected_count"],
        "accepted_count": caption_scope["accepted_count"],
        "rejected_count": caption_scope["rejected_count"],
        "unresolved_count": caption_scope["unresolved_count"],
        "bucket": BUCKET,
        "model_identity": "wan_stereo_dual",
        "cache_namespace": "wan_stereo",
        "pipeline_cache_contract": {
            field: cache_pipeline_contract[field]
            for field in (
                "bucket",
                "model_type",
                "namespace",
                "fresh_only",
                "cache_text_embeddings",
                "dtype",
                "transformer_dtype",
                "domain_label",
                "dataset_view_role",
                "reserved_namespace_role",
                "dataset_template_role",
                "dataset_template_sha256",
                "train_template_role",
                "train_template_sha256",
            )
        },
        "cache_role": cache_role,
        "output_dir_role": configs["output_dir_role"],
        "caching_batch_size": configs["caching_batch_size"],
        "inputs": input_identities,
        "code": code_identities,
        "model": model_identities,
        "controllers": controllers,
        "rooted_tree_policy": {
            "code_tree_complete": True,
            "model_tree_complete": True,
            "excluded_directory_names": sorted(TREE_EXCLUDED_DIRECTORIES),
            "caller_declarations_must_cover_complete_tree": True,
        },
        "config_render": config_render,
        "media": media_identities,
        "caption_dataset_view": caption_dataset["contract"],
        "caption_dataset_sources": caption_dataset["source_identities"],
        "caption_dataset_hardlinks": caption_dataset["hardlink_mapping"],
        "execution": execution,
        "plan_identity": plan_identity,
    }
    require(not contains_absolute_machine_path(contract_material),
            "portable cache contract contains an absolute machine path")
    contract_hash = canonical_json_sha256(contract_material)

    watched: dict[str, tuple[Path, dict[str, Any]]] = {}
    fixed_paths = {
        input_identities["pipeline_contract"]["role"]: args.pipeline_contract.resolve(strict=True),
        input_identities["official_sources_lock"]["role"]: args.official_sources_lock.resolve(strict=True),
        input_identities["release_plan"]["role"]: args.release_plan.resolve(strict=True),
        input_identities["shard_manifest"]["role"]: args.shard_manifest.resolve(strict=True),
        input_identities["caption_manifest"]["role"]: args.caption_manifest.resolve(strict=True),
        input_identities["caption_gate"]["role"]: args.caption_gate.resolve(strict=True),
        input_identities["dataset_config"]["role"]: args.dataset_config.resolve(strict=True),
        input_identities["train_config"]["role"]: args.train_config.resolve(strict=True),
        input_identities["environment_config"]["role"]: args.environment_json.resolve(strict=True),
        launcher_identity["role"]: launcher,
        runtime_identity["payload"]["python"]["executable_identity"]["role"]: runtime_python,
    }
    identity_by_role = {
        item["role"]: item
        for item in (
            list(input_identities.values())
            + code_identities
            + model_identities
            + controllers
            + template_identities
            + media_identities
            + caption_dataset["source_identities"]
            + [
                launcher_identity,
                runtime_identity["payload"]["python"]["executable_identity"],
            ]
        )
    }
    fixed_paths[template_identities[0]["role"]] = dataset_template.resolve(strict=True)
    fixed_paths[template_identities[1]["role"]] = train_template.resolve(strict=True)
    controller_paths = [
        Path(__file__).resolve(),
        MODULE_ROOT / "check_cache_gate_81f.py",
        MODULE_ROOT / "contract_utils.py",
        MODULE_ROOT / "state_store.py",
    ]
    fixed_paths.update(declared_path_map(MODULE_ROOT, controller_paths, "controller"))
    fixed_paths.update(caption_dataset["watched_paths"])
    for role, path in fixed_paths.items():
        require(role in identity_by_role, f"watched role has no identity: {role}")
        watched[role] = (path, identity_by_role[role])

    return {
        "args": args,
        "bundle": bundle,
        "release_id": release_id,
        "shard_id": shard_id,
        "worker_id": worker_id,
        "workspace": workspace,
        "plan_identity": plan_identity,
        "ordered_stems": ordered_stems,
        "caption_scope": caption_scope,
        "captions": captions,
        "caption_dataset_root": caption_dataset_root,
        "caption_dataset_contract": caption_dataset["contract"],
        "caption_dataset_source_identities": caption_dataset["source_identities"],
        "caption_dataset_view_identities": caption_dataset["view_identities"],
        "caption_dataset_hardlinks": caption_dataset["hardlink_mapping"],
        "right_root": configs["right_root"],
        "left_root": configs["left_root"],
        "caption_manifest": configs["configured_manifest"],
        "output_dir": configs["output_dir"],
        "cache_root": cache_root,
        "cache_role": cache_role,
        "code_root": code_root,
        "model_root": model_root,
        "code_tree_identities": code_identities,
        "model_tree_identities": model_identities,
        "command": command,
        "portable_argv": portable_argv,
        "environment": environment,
        "launcher_mode": args.launcher_mode,
        "launcher": launcher,
        "runtime_python": runtime_python,
        "runtime_identity": runtime_identity,
        "contract_material": contract_material,
        "contract_hash": contract_hash,
        "reservation_payload": None,
        "watched": watched,
    }


def revalidate_context_inputs(context: dict[str, Any]) -> None:
    for path, identity in context["watched"].values():
        require_identity(path, identity)
    require(snapshot_complete_tree(context["code_root"], "code_tree")
            == context["code_tree_identities"],
            "complete code tree changed during cache generation")
    require(snapshot_complete_tree(context["model_root"], "model_tree")
            == context["model_tree_identities"],
            "complete model tree changed during cache generation")
    runtime_identity, runtime_python = collect_runtime_identity(
        launcher_mode=context["launcher_mode"],
        launcher=context["launcher"],
        environment=context["environment"],
        cwd=context["code_root"],
    )
    require(runtime_python == context["runtime_python"],
            "runtime Python executable changed during cache generation")
    require(runtime_identity == context["runtime_identity"],
            "runtime identity changed during cache generation")
    dataset = audit_caption_dataset_view(
        workspace=context["workspace"],
        dataset_root=context["caption_dataset_root"],
        ordered_stems=context["ordered_stems"],
        allow_cache_namespace=context["cache_root"].exists(),
    )
    require(dataset["captions"] == context["captions"],
            "caption text changed during cache generation")
    require(dataset["view_identities"] == context["caption_dataset_view_identities"],
            "caption dataset payload identities changed during cache generation")
    require(dataset["source_identities"] == context["caption_dataset_source_identities"],
            "canonical/caption source identities changed during cache generation")
    require(dataset["hardlink_mapping"] == context["caption_dataset_hardlinks"],
            "caption dataset hardlink relations changed during cache generation")
    require(dataset["contract"] == context["caption_dataset_contract"],
            "caption dataset view contract changed during cache generation")
    require(not context["output_dir"].exists() and not context["output_dir"].is_symlink(),
            "cache-only execution unexpectedly created a training output directory")


def common_argument_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--caption-manifest", type=Path, required=True)
    parser.add_argument("--caption-gate", type=Path, required=True)
    parser.add_argument("--caption-dataset-root", type=Path, required=True)
    parser.add_argument("--release-plan", type=Path, required=True)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--expected-clips", type=int, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--train-config", type=Path)
    parser.add_argument("--dataset-template", type=Path)
    parser.add_argument("--train-template", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, required=True)
    parser.add_argument("--code-file", type=Path, action="append")
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-file", type=Path, action="append")
    parser.add_argument("--environment-json", type=Path, required=True)
    parser.add_argument("--launcher-mode", choices=("deepspeed", "direct"), default="deepspeed")
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--pipeline-contract", type=Path, required=True)
    parser.add_argument("--official-sources-lock", type=Path, default=DEFAULT_OFFICIAL_SOURCES_LOCK)
    return parser


def add_forbidden_stage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--regenerate-cache", "--regenerate_cache", dest="regenerate_cache", action="store_true"
    )
    parser.add_argument("--trust-cache", "--trust_cache", dest="trust_cache", action="store_true")
    parser.add_argument("--delete-cache", dest="delete_cache", action="store_true")
    parser.add_argument("--delete", dest="delete_cache", action="store_true")
    parser.add_argument("--remove", dest="delete_cache", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--move", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--i-know-what-i-am-doing",
        "--i_know_what_i_am_doing",
        dest="i_know_what_i_am_doing",
        action="store_true",
    )
    parser.add_argument("--dump-dataset", "--dump_dataset", dest="dump_dataset", action="store_true")
    parser.add_argument("--retry-failed", dest="retry_failed", action="store_true")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = common_argument_parser(__doc__ or STAGE)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=86400)
    add_forbidden_stage_options(parser)
    return parser.parse_args(argv)


def cache_stage_paths(workspace: Path, shard_id: str) -> dict[str, Path]:
    return {
        "receipt": workspace / "receipts" / STAGE / f"{shard_id}.json",
        "failure": workspace / "failures" / STAGE / f"{shard_id}.json",
        "log": workspace / "logs" / STAGE / f"{shard_id}.log",
        "state": workspace / "state.sqlite3",
    }


def stable_cache_audit(context: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    before = snapshot_tree(context["cache_root"], "cache")
    audit = audit_cache(
        cache_root=context["cache_root"],
        right_root=context["right_root"],
        left_root=context["left_root"],
        caption_manifest=context["caption_manifest"],
        ordered_stems=context["ordered_stems"],
        captions=context["captions"],
    )
    after = snapshot_tree(context["cache_root"], "cache")
    require(before == after, "cache tree changed during the read-only audit")
    reservation = audit["reservation"]["payload"]
    for field, expected in (
        ("pipeline_release", context["bundle"]["pipeline_release"]),
        ("release_id", context["release_id"]),
        ("shard_id", context["shard_id"]),
        ("contract_hash", context["contract_hash"]),
    ):
        require(reservation.get(field) == expected,
                f"cache reservation marker mismatch for {field}")
    expected_reservation = context.get("reservation_payload")
    if expected_reservation is not None:
        require(reservation == expected_reservation,
                "cache reservation marker changed after atomic reservation")
    return audit, after


def reserve_cache_root(context: dict[str, Any], attempt_id: str) -> dict[str, Any]:
    cache_root = context["cache_root"]
    require(not cache_root.exists() and not cache_root.is_symlink(),
            "cache root appeared before atomic reservation")
    require_safe_output_path(cache_root, context["workspace"], "atomic cache reservation")
    cache_root.mkdir(parents=True, exist_ok=False)
    payload = {
        "schema_version": 1,
        "status": "reserved",
        "stage": STAGE,
        "pipeline_release": context["bundle"]["pipeline_release"],
        "release_id": context["release_id"],
        "shard_id": context["shard_id"],
        "worker_id": context["worker_id"],
        "attempt_id": attempt_id,
        "contract_hash": context["contract_hash"],
        "fresh_root_created_by_controller": True,
    }
    require(not contains_absolute_machine_path(payload),
            "cache reservation marker contains an absolute path")
    marker = cache_root / CACHE_RESERVATION_FILE
    marker_bytes = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    # The root was just acquired with mkdir(exist_ok=False), so an exclusive
    # create is the no-replace commit primitive here.  Using the general
    # immutable publisher would deliberately retain its staging hardlink
    # inside the cache payload and make the exact cache-root audit fail.
    with marker.open("xb") as handle:
        handle.write(marker_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    fsync_directory(cache_root)
    context["reservation_payload"] = payload
    return payload


def portable_error_message(message: str, context: dict[str, Any]) -> str:
    result = message
    replacements = (
        (context["workspace"], "<workspace>"),
        (context["code_root"], "<code_root>"),
        (context["model_root"], "<model_root>"),
    )
    for root, marker in replacements:
        candidates = {str(root), root.as_posix()}
        for candidate in sorted(candidates, key=len, reverse=True):
            result = result.replace(candidate, marker)
    return result


def record_failure(
    *,
    context: dict[str, Any],
    paths: dict[str, Path],
    attempt_id: str,
    error: Exception,
) -> dict[str, Any]:
    log_identity: dict[str, Any] | None = None
    if paths["log"].is_file() and not paths["log"].is_symlink():
        log_identity = stable_file_identity(
            paths["log"], paths["log"].relative_to(context["workspace"]).as_posix()
        )
    failure = {
        "schema_version": 1,
        "status": "failed_requires_fresh_generation",
        "stage": STAGE,
        "pipeline_release": context["bundle"]["pipeline_release"],
        "release_id": context["release_id"],
        "shard_id": context["shard_id"],
        "worker_id": context["worker_id"],
        "attempt_id": attempt_id,
        "contract_hash": context["contract_hash"],
        "cache_role": context["cache_role"],
        "error_type": type(error).__name__,
        "error": portable_error_message(str(error), context),
        "log": log_identity,
        "partial_cache_files": best_effort_tree(context["cache_root"], "partial_cache"),
        "retry_policy": "new_workspace_and_new_generation_only",
        "cleanup_performed": False,
        "move_performed": False,
        "upload_performed": False,
    }
    require(not contains_absolute_machine_path(failure),
            "failure evidence contains an absolute machine path")
    atomic_publish_json(paths["failure"], failure)
    return failure


def run_stage(args: argparse.Namespace) -> dict[str, Any]:
    require(args.timeout_seconds > 0, "timeout_seconds must be positive")
    context = prepare_context(args, cache_mode="fresh")
    paths = cache_stage_paths(context["workspace"], context["shard_id"])
    for label, path in paths.items():
        require_safe_output_path(path, context["workspace"], f"cache stage {label}")
    require(not paths["receipt"].exists() and not paths["receipt"].is_symlink(),
            "cache success receipt already exists")
    require(not paths["failure"].exists() and not paths["failure"].is_symlink(),
            "prior cache failure evidence exists; use a fresh generation/workspace")
    require(not paths["log"].exists() and not paths["log"].is_symlink(),
            "cache execution log already exists")

    key = ItemKey(
        context["bundle"]["pipeline_release"],
        context["release_id"],
        context["shard_id"],
        STAGE,
        context["shard_id"],
        context["contract_hash"],
    )
    with StateStore(paths["state"]) as store:
        prior_rows = store.connection.execute(
            """
            SELECT status, contract_hash, attempt_id FROM item_state
            WHERE pipeline_release=? AND release_id=? AND shard_id=?
              AND stage=? AND item_id=?
            """,
            (
                context["bundle"]["pipeline_release"],
                context["release_id"],
                context["shard_id"],
                STAGE,
                context["shard_id"],
            ),
        ).fetchall()
        require(not prior_rows,
                "this workspace already has cache state; use a fresh generation/workspace")
        claim = store.claim(key, context["worker_id"])
        require(claim.get("outcome") == "claimed",
                f"cache shard is not claimable: {claim.get('outcome')}/{claim.get('status')}")
        attempt_id = str(claim["attempt_id"])
        try:
            require(not context["cache_root"].exists() and not context["cache_root"].is_symlink(),
                    "cache root appeared after claim; refusing possible overwrite")
            revalidate_context_inputs(context)
            reserve_cache_root(context, attempt_id)
            paths["log"].parent.mkdir(parents=True, exist_ok=True)
            require_safe_output_path(paths["log"], context["workspace"], "cache execution log")
            with paths["log"].open("x", encoding="utf-8", newline="\n") as log_handle:
                completed = subprocess.run(
                    context["command"],
                    cwd=context["code_root"],
                    env=context["environment"],
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="backslashreplace",
                    timeout=args.timeout_seconds,
                    check=False,
                )
                log_handle.flush()
                os.fsync(log_handle.fileno())
            require(completed.returncode == 0,
                    f"cache command exited with status {completed.returncode}")
            require(context["cache_root"].is_dir() and not context["cache_root"].is_symlink(),
                    "cache command returned success without a valid cache root")
            audit, cache_tree = stable_cache_audit(context)
            revalidate_context_inputs(context)
            log_identity = stable_file_identity(
                paths["log"], paths["log"].relative_to(context["workspace"]).as_posix()
            )
            receipt = {
                "schema_version": 1,
                "status": "complete",
                "stage": STAGE,
                "pipeline_release": context["bundle"]["pipeline_release"],
                "release_id": context["release_id"],
                "shard_id": context["shard_id"],
                "worker_id": context["worker_id"],
                "attempt_id": attempt_id,
                "contract_hash": context["contract_hash"],
                "contract": context["contract_material"],
                "runtime_identity": context["runtime_identity"],
                "execution_log": log_identity,
                "cache": {
                    "role": context["cache_role"],
                    "file_count": len(cache_tree),
                    "files": cache_tree,
                    "audit": audit,
                },
                "safety": {
                    "cache_root_was_fresh": True,
                    "regenerate_cache": False,
                    "trust_cache": False,
                    "destructive_flags": False,
                    "cleanup_performed": False,
                    "move_performed": False,
                    "upload_performed": False,
                    "failed_retry_policy": "new_workspace_and_new_generation_only",
                },
            }
            require(not contains_absolute_machine_path(receipt),
                    "cache receipt contains an absolute machine path")
            atomic_publish_json(paths["receipt"], receipt)
            receipt_role = paths["receipt"].relative_to(context["workspace"]).as_posix()
            store.complete(key, attempt_id, portable_role(receipt_role, "cache receipt"))
            return receipt
        except Exception as error:
            failure_error: Exception | None = None
            try:
                failure = record_failure(
                    context=context,
                    paths=paths,
                    attempt_id=attempt_id,
                    error=error,
                )
            except Exception as record_error:  # preserve both failures in state evidence
                failure = {
                    "status": "failure_evidence_publish_failed",
                    "error_type": type(error).__name__,
                    "error": portable_error_message(str(error), context),
                    "record_error_type": type(record_error).__name__,
                    "record_error": portable_error_message(str(record_error), context),
                }
                failure_error = record_error
            store.fail(key, attempt_id, failure)
            if failure_error is not None:
                raise CacheContractError(
                    f"cache failed and failure evidence could not be published: {failure_error}"
                ) from error
            raise


def main(argv: list[str] | None = None) -> int:
    try:
        receipt = run_stage(parse_args(argv))
    except Exception as error:
        print(
            json.dumps(
                {"status": "fail", "error_type": type(error).__name__, "error": str(error)},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    if RUNTIME_PROBE_ARGUMENT in sys.argv[1:]:
        raise SystemExit(emit_runtime_probe())
    raise SystemExit(main())
