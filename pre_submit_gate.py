#!/usr/bin/env python3
"""General-purpose pre-submission hard gate for Darwin Auto-Solver.

Competition-agnostic enforcement across three delivery surfaces:
  1. `solution` — validates/sanitizes solution.yaml (relative values_file,
     forbids raw `authors` strings, verifies `auto_create_task`, optional
     CompetitionSpec contract check).
  2. `docker`   — scans image history & inspect config for leaked secrets or
     host credential paths, checks size/platform/start.sh, and runs an
     offline (`--network=none`) + optional GPU container readiness & generic
     smoke check while scanning logs for fatal native/CUDA/glibc errors.
  3. `git`      — verifies every build-context COPY/ADD source in declared
     Dockerfiles exists in the target git tree and is not excluded by
     `.dockerignore`, checks optional YAML enabled-module budgets, and guards
     against oversized committed binaries.

Zero competition-specific field names, filenames, or domain logic are embedded.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any


SECRET_VALUE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_or_relay_sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")),
    ("github_classic_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
]

SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:^|_)(?:API_KEY|SECRET_KEY|ACCESS_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|RELAY_KEY|PASSWORD|PASSWD|BEARER_TOKEN)$",
    re.I,
)

HOST_CREDENTIAL_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("darvin_cli_profile", re.compile(r"\.darvin-cli/profiles/")),
    ("lark_cli_store", re.compile(r"\.lark-cli/config\.json|\.local/share/lark-cli")),
    ("git_credentials", re.compile(r"\.git-credentials\b")),
    ("docker_auth_config", re.compile(r"\.docker/config\.json\b")),
    ("ssh_private_key", re.compile(r"\.ssh/id_(?:rsa|ed25519|ecdsa)\b")),
    ("agent_secret_mount", re.compile(r"/run/agent-(?:home|secrets)/")),
]

# External/internal LLM & media API gateways disallowed under the default
# `offline` policy (reversible via explicit `--network-mode hybrid` once
# competition charts cleanly separate sanctioned API subnets).
DISALLOWED_OFFLINE_GATEWAY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("internal_phanrouter_gateway", re.compile(r"phanrouter|cloud\.phanthy\.com|172\.26\.1\.71", re.I)),
    (
        "external_cloud_llm_api",
        re.compile(
            r"https?://(?:api\.openai\.com|generativelanguage\.googleapis\.com|api\.anthropic\.com|"
            r"dashscope\.aliyuncs\.com|api\.deepseek\.com|openrouter\.ai/api|api\.minimax\.chat)",
            re.I,
        ),
    ),
]

DISALLOWED_OFFLINE_ENV_READ_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "disallowed_offline_env_read",
        re.compile(
            r"(?:\b(?:os\.)?getenv\s*\(\s*|\b(?:os\.)?environ\.get\s*\(\s*|\b(?:os\.)?environ\s*\[\s*|"
            r"\bprocess\.env\s*\[\s*|\bprocess\.env\.)['\"]?"
            r"(?:MODEL_API_KEY|MODEL_BASE_URL|OPENAI_API_KEY|OPENAI_BASE_URL)['\"]?"
            r"|\$\{?(?:MODEL_API_KEY|MODEL_BASE_URL|OPENAI_API_KEY|OPENAI_BASE_URL)\b"
        ),
    ),
]

SOURCE_SCAN_EXTS = {".py", ".sh", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".js", ".ts"}
SOURCE_SCAN_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "site-packages",
    "dist-packages",
    "venv",
    ".venv",
    "pylibs",
    "devlibs",
    "pipcache",
    "models",
    "weights",
    "checkpoints",
    "hf_cache",
}

BENIGN_SECRET_VALUES = {
    "",
    "none",
    "null",
    "nil",
    "dummy",
    "empty",
    "unset",
    "placeholder",
    "changeme",
    "change_me",
    "todo",
    "false",
    "true",
    "0",
    "1",
}

FATAL_LOG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("missing_cuda_cublas", re.compile(r"libcublas(?:Lt)?\.so[0-9.]*.*(?:cannot open|not found)", re.I)),
    ("missing_cuda_cudnn", re.compile(r"libcudnn[^\s]*\.so[0-9.]*.*(?:cannot open|not found)", re.I)),
    ("missing_cuda_runtime", re.compile(r"libcudart\.so[0-9.]*.*(?:cannot open|not found)", re.I)),
    ("execstack_error", re.compile(r"cannot enable executable stack", re.I)),
    ("glibc_version_mismatch", re.compile(r"GLIBC_[0-9.]+['`\"]?\s+not found", re.I)),
    ("libstdc_version_mismatch", re.compile(r"GLIBCXX_[0-9.]+['`\"]?\s+not found", re.I)),
    ("native_crash", re.compile(r"Segmentation fault|Illegal instruction|core dumped", re.I)),
    ("missing_model_file", re.compile(r"\bNO_SUCHFILE\b|FileNotFoundError[^\n]*(?:\.onnx|\.bin|\.pt|\.pth|\.safetensors|\.gguf)", re.I)),
    ("unhandled_traceback", re.compile(r"Traceback \(most recent call last\):")),
]


def _load_yaml(path: Path) -> Any:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"PyYAML is required: {exc}") from exc
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _dump_yaml(data: Any) -> str:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"PyYAML is required: {exc}") from exc
    return yaml.safe_dump(data, allow_unicode=True, sort_keys=False)


def _run(cmd: list[str], *, timeout: float = 60.0, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _redact(text: str) -> str:
    redacted = text
    for _, pat in SECRET_VALUE_PATTERNS:
        redacted = pat.sub("[REDACTED_SECRET]", redacted)
    redacted = re.sub(
        r"([A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)[A-Za-z0-9_]*\s*=\s*)([^\s'\";]+)",
        r"\1[REDACTED]",
        redacted,
        flags=re.I,
    )
    return redacted[:240]


def _is_benign_secret_value(raw: str) -> bool:
    v = raw.strip().strip("'\"")
    if not v or v.lower() in BENIGN_SECRET_VALUES:
        return True
    if v.startswith("$") or (v.startswith("<") and v.endswith(">")):
        return True
    return False


def scan_text_for_secrets(source_label: str, text: str) -> list[dict[str, str]]:
    """Scan a single string (ENV line, ARG line, or Docker history layer) for leaks."""
    findings: list[dict[str, str]] = []
    if not text:
        return findings
    for kind, pat in SECRET_VALUE_PATTERNS:
        if pat.search(text):
            findings.append({
                "source": source_label,
                "kind": kind,
                "snippet": _redact(text),
            })
    for kind, pat in HOST_CREDENTIAL_PATH_PATTERNS:
        if pat.search(text):
            findings.append({
                "source": source_label,
                "kind": kind,
                "snippet": _redact(text),
            })
    # Detect explicit KEY=VALUE assignments in ENV/ARG/config lines
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s'\";]+|'[^']*'|\"[^\"]*\")", text):
        key, val = match.group(1), match.group(2)
        if SENSITIVE_KEY_PATTERN.search(key) and not _is_benign_secret_value(val):
            findings.append({
                "source": source_label,
                "kind": f"sensitive_env_or_arg:{key}",
                "snippet": f"{key}=[REDACTED]",
            })
    return findings


def scan_image_metadata_for_secrets(
    inspect_obj: dict[str, Any],
    history_lines: list[str],
) -> list[dict[str, str]]:
    """Pure-function scanner over docker inspect JSON and docker history lines."""
    findings: list[dict[str, str]] = []
    cfg = inspect_obj.get("Config") or {}
    for env_entry in cfg.get("Env") or []:
        if not isinstance(env_entry, str):
            continue
        if "=" in env_entry:
            k, v = env_entry.split("=", 1)
            if SENSITIVE_KEY_PATTERN.search(k) and not _is_benign_secret_value(v):
                findings.append({
                    "source": "Config.Env",
                    "kind": f"sensitive_env:{k}",
                    "snippet": f"{k}=[REDACTED]",
                })
        findings.extend(scan_text_for_secrets("Config.Env", env_entry))
    for field in ("Cmd", "Entrypoint"):
        val = cfg.get(field)
        if isinstance(val, list):
            joined = " ".join(str(x) for x in val)
            findings.extend(scan_text_for_secrets(f"Config.{field}", joined))
        elif isinstance(val, str):
            findings.extend(scan_text_for_secrets(f"Config.{field}", val))
    labels = cfg.get("Labels") or {}
    if isinstance(labels, dict):
        for lk, lv in labels.items():
            findings.extend(scan_text_for_secrets(f"Config.Labels.{lk}", f"{lk}={lv}"))
    for idx, line in enumerate(history_lines):
        findings.extend(scan_text_for_secrets(f"history[{idx}]", line))
    # Deduplicate while preserving order
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, str]] = []
    for item in findings:
        sig = (item["source"], item["kind"], item["snippet"])
        if sig not in seen:
            seen.add(sig)
            unique.append(item)
    return unique


def scan_logs_for_fatal_errors(log_text: str) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    for kind, pat in FATAL_LOG_PATTERNS:
        m = pat.search(log_text)
        if m:
            start = max(0, m.start() - 60)
            end = min(len(log_text), m.end() + 100)
            hits.append({"kind": kind, "snippet": log_text[start:end].replace("\n", " ")})
    return hits


def scan_source_tree_for_compliance(
    root: Path,
    *,
    allow_external_api: bool = False,
    allow_precomputed: bool = False,
) -> list[dict[str, str]]:
    """Scan a SUT source directory for hardcoded secrets, disallowed API gateways,
    and test-set precomputed lookup tables (excluding third-party library dirs)."""
    findings: list[dict[str, str]] = []
    if not root.exists():
        return findings
    has_precomputed_dir = False
    precomputed_lookup_files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in SOURCE_SCAN_SKIP_DIRS and not d.startswith("imglibs")
        ]
        if Path(dirpath).name.lower() in {"precomputed", "precomputed_cache"}:
            has_precomputed_dir = True
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            if fp.suffix.lower() not in SOURCE_SCAN_EXTS and not fn.startswith(".env"):
                continue
            try:
                if fp.stat().st_size > 512 * 1024:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = str(fp.relative_to(root))
            for kind, pat in SECRET_VALUE_PATTERNS:
                if pat.search(txt):
                    findings.append({"source": rel, "kind": kind, "snippet": _redact(pat.search(txt).group(0))})  # type: ignore[union-attr]
            for kind, pat in HOST_CREDENTIAL_PATH_PATTERNS:
                if pat.search(txt):
                    findings.append({"source": rel, "kind": kind, "snippet": _redact(pat.search(txt).group(0))})  # type: ignore[union-attr]
            if not allow_external_api:
                for kind, pat in DISALLOWED_OFFLINE_GATEWAY_PATTERNS + DISALLOWED_OFFLINE_ENV_READ_PATTERNS:
                    m = pat.search(txt)
                    if m:
                        findings.append({"source": rel, "kind": kind, "snippet": _redact(m.group(0))})
            if not allow_precomputed and re.search(r"precomputed", txt, re.I) and re.search(r"\b(?:phash|sha256|md5|entries\.json)\b", txt, re.I):
                precomputed_lookup_files.append(rel)
    if not allow_precomputed and has_precomputed_dir and precomputed_lookup_files:
        findings.append({
            "source": ",".join(precomputed_lookup_files[:5]),
            "kind": "test_set_precompute_lookup",
            "snippet": "precomputed/ directory paired with hash/manifest lookup in SUT source",
        })
    return findings


def _build_in_image_compliance_script(*, allow_external_api: bool, allow_precomputed: bool) -> str:
    """Self-contained Python scanner piped via stdin into an ephemeral --network=none container."""
    secret_pats = [(k, p.pattern, p.flags) for k, p in SECRET_VALUE_PATTERNS + HOST_CREDENTIAL_PATH_PATTERNS]
    gw_pats = [(k, p.pattern, p.flags) for k, p in DISALLOWED_OFFLINE_GATEWAY_PATTERNS + DISALLOWED_OFFLINE_ENV_READ_PATTERNS]
    return (
        "import json, os, re, sys\n"
        f"SECRET_PATS = {secret_pats!r}\n"
        f"GW_PATS = {gw_pats!r}\n"
        f"EXTS = {sorted(SOURCE_SCAN_EXTS)!r}\n"
        f"SKIP = {sorted(SOURCE_SCAN_SKIP_DIRS)!r}\n"
        f"ALLOW_API = {allow_external_api!r}\n"
        f"ALLOW_PRECOMP = {allow_precomputed!r}\n"
        "root = os.getcwd()\n"
        "findings = []\n"
        "has_precomp = False\n"
        "precomp_refs = []\n"
        "for dp, dns, fns in os.walk(root):\n"
        "    dns[:] = [d for d in dns if d not in SKIP and not d.startswith('imglibs')]\n"
        "    if os.path.basename(dp).lower() in ('precomputed', 'precomputed_cache'):\n"
        "        has_precomp = True\n"
        "    for fn in sorted(fns):\n"
        "        ext = os.path.splitext(fn)[1].lower()\n"
        "        if ext not in EXTS and not fn.startswith('.env'):\n"
        "            continue\n"
        "        fp = os.path.join(dp, fn)\n"
        "        try:\n"
        "            if os.path.getsize(fp) > 524288:\n"
        "                continue\n"
        "            txt = open(fp, encoding='utf-8', errors='replace').read()\n"
        "        except OSError:\n"
        "            continue\n"
        "        rel = os.path.relpath(fp, root)\n"
        "        for kind, pat, flg in SECRET_PATS:\n"
        "            if re.search(pat, txt, flg):\n"
        "                findings.append({'source': rel, 'kind': kind, 'snippet': '[REDACTED_SECRET]'})\n"
        "        if not ALLOW_API:\n"
        "            for kind, pat, flg in GW_PATS:\n"
        "                m = re.search(pat, txt, flg)\n"
        "                if m:\n"
        "                    findings.append({'source': rel, 'kind': kind, 'snippet': m.group(0)[:120]})\n"
        "        if (not ALLOW_PRECOMP) and re.search(r'precomputed', txt, re.I) and re.search(r'\\b(?:phash|sha256|md5|entries\\.json)\\b', txt, re.I):\n"
        "            precomp_refs.append(rel)\n"
        "if (not ALLOW_PRECOMP) and has_precomp and precomp_refs:\n"
        "    findings.append({'source': ','.join(precomp_refs[:5]), 'kind': 'test_set_precompute_lookup', 'snippet': 'precomputed/ dir + hash/manifest lookup'})\n"
        "print(json.dumps(findings))\n"
    )


def validate_solution_yaml(
    config_path: Path,
    *,
    allow_no_create_task: bool = False,
    sanitize_in_place: bool = False,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "mode": "solution",
        "config": str(config_path),
        "status": "PASS",
        "checks": [],
        "errors": [],
        "warnings": [],
    }
    if not config_path.is_file():
        report["status"] = "FAIL"
        report["errors"].append(f"solution config not found: {config_path}")
        return report
    try:
        data = _load_yaml(config_path)
    except Exception as exc:
        report["status"] = "FAIL"
        report["errors"].append(f"failed to parse solution YAML: {exc}")
        return report
    if not isinstance(data, dict):
        report["status"] = "FAIL"
        report["errors"].append("solution.yaml root must be a YAML mapping")
        return report

    mutated = False
    # 1. authors field check
    if "authors" in data and data["authors"]:
        if sanitize_in_place:
            data.pop("authors", None)
            mutated = True
            report["warnings"].append("removed `authors` field during sanitize-in-place")
        else:
            report["errors"].append(
                "`authors` must be omitted in solution.yaml (raw wallet strings trigger backend HTTP 500 PARTIAL_SUCCESS; owner is inferred from auth session)"
            )
    report["checks"].append({"name": "no_raw_authors", "ok": "authors" not in data or not data.get("authors")})

    # 2. values_file relative path check
    vf = data.get("values_file")
    if vf is not None:
        vf_str = str(vf).strip()
        is_abs = vf_str.startswith("/") or bool(re.match(r"^[A-Za-z]:\\", vf_str))
        escapes = posixpath.normpath(vf_str).startswith("..")
        if is_abs:
            candidate_name = Path(vf_str).name
            if sanitize_in_place and (config_path.parent / candidate_name).is_file():
                data["values_file"] = f"./{candidate_name}"
                vf_str = data["values_file"]
                is_abs = False
                mutated = True
                report["warnings"].append(f"rewrote absolute values_file to relative {vf_str}")
            else:
                report["errors"].append(f"values_file must be a relative path, got: {vf_str}")
        if escapes:
            report["errors"].append(f"values_file must not escape config directory: {vf_str}")
        resolved_vf = (config_path.parent / vf_str).resolve()
        if not is_abs and not resolved_vf.is_file():
            report["errors"].append(f"values_file does not exist relative to solution.yaml: {resolved_vf}")
        report["checks"].append({
            "name": "values_file_relative_exists",
            "value": vf_str,
            "ok": (not is_abs) and (not escapes) and resolved_vf.is_file(),
        })
    else:
        report["checks"].append({"name": "values_file_relative_exists", "value": None, "ok": True})

    # 3. auto_create_task check
    act = data.get("auto_create_task")
    if act is not True:
        if sanitize_in_place and not allow_no_create_task:
            data["auto_create_task"] = True
            act = True
            mutated = True
            report["warnings"].append("set auto_create_task: true during sanitize-in-place")
        elif not allow_no_create_task:
            report["errors"].append(
                f"auto_create_task must be explicitly true for leaderboard submission (got {act!r}); pass --allow-no-create-task for dry-run"
            )
    report["checks"].append({"name": "auto_create_task", "value": act, "ok": act is True or allow_no_create_task})

    if mutated:
        config_path.write_text(_dump_yaml(data), encoding="utf-8")
        report["sanitized"] = True

    # 4. Optional CompetitionSpec contract check (delegating to sibling submission_contract_gate if present)
    if spec_path is not None and vf is not None:
        resolved_vf = (config_path.parent / str(data["values_file"])).resolve()
        gate_script = Path(__file__).resolve().parent / "submission_contract_gate.py"
        if gate_script.is_file() and resolved_vf.is_file():
            # The CompetitionSpec may be passed relative to the run directory
            # (e.g. `--spec competition_spec.json` with CWD=<run>), but the
            # spec actually lives under <run>/ws/competition_spec.json rather
            # than at the run directory root. Resolve it there when the
            # literally given path does not exist.
            if not spec_path.is_file():
                ws_alt = spec_path.resolve().parent / "ws" / spec_path.name
                if ws_alt.is_file():
                    spec_path = ws_alt
            # The contract requires the final immutable image digest; derive it
            # from the solution's training_image (e.g.
            # harbor.cont:tag@sha256:...) the same way the harness passes it.
            gate_args: list[str] = [sys.executable, str(gate_script), "--spec", str(spec_path), "--values", str(resolved_vf)]
            digest = None
            training_image = data.get("training_image")
            if isinstance(training_image, str) and "@" in training_image:
                digest = training_image.rsplit("@", 1)[1]
            if digest and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                gate_args.append("--image-digest")
                gate_args.append(digest)
            res = _run(gate_args)
            ok = res.returncode == 0
            report["checks"].append({
                "name": "submission_contract_gate",
                "ok": ok,
                "exit_code": res.returncode,
            })
            if not ok:
                report["errors"].append(f"submission_contract_gate failed: {(res.stdout or res.stderr).strip()[:400]}")

    if report["errors"]:
        report["status"] = "FAIL"
    return report


def parse_dockerfile_copy_sources(dockerfile_text: str) -> list[dict[str, Any]]:
    """Extract build-context COPY/ADD source paths from a Dockerfile.

    Properly ignores multi-stage `COPY --from=<stage|image>` and HTTP(S) URLs.
    """
    # Join backslash-continued lines
    logical_lines: list[tuple[int, str]] = []
    buf = ""
    start_line = 1
    for lineno, raw in enumerate(dockerfile_text.splitlines(), 1):
        stripped = raw.strip()
        if not buf:
            if not stripped or stripped.startswith("#"):
                continue
            start_line = lineno
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
        else:
            buf += raw
            logical_lines.append((start_line, buf.strip()))
            buf = ""
    if buf.strip():
        logical_lines.append((start_line, buf.strip()))

    entries: list[dict[str, Any]] = []
    for lineno, line in logical_lines:
        m = re.match(r"^(COPY|ADD)\s+(.*)$", line, re.I)
        if not m:
            continue
        inst = m.group(1).upper()
        rest = m.group(2).strip()
        # Strip leading flags like --chown=..., --chmod=..., --from=..., --link
        from_stage: str | None = None
        while rest.startswith("--"):
            parts = rest.split(None, 1)
            flag = parts[0]
            rest = parts[1].strip() if len(parts) > 1 else ""
            if flag.startswith("--from="):
                from_stage = flag.split("=", 1)[1]
        if from_stage is not None:
            continue
        if not rest:
            continue
        if rest.startswith("["):
            try:
                tokens = json.loads(rest)
                if not isinstance(tokens, list) or len(tokens) < 2:
                    continue
                sources = [str(x) for x in tokens[:-1]]
            except json.JSONDecodeError:
                continue
        else:
            try:
                tokens = shlex.split(rest)
            except ValueError:
                tokens = rest.split()
            if len(tokens) < 2:
                continue
            sources = tokens[:-1]
        for src in sources:
            if re.match(r"^https?://", src, re.I):
                continue
            entries.append({"line": lineno, "instruction": inst, "source": src})
    return entries


def _load_dockerignore_rules(text: str) -> list[tuple[bool, str]]:
    rules: list[tuple[bool, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pat = line[1:].strip() if negated else line
        pat = pat.lstrip("./")
        if pat:
            rules.append((negated, pat))
    return rules


def _is_ignored(rel_path: str, rules: list[tuple[bool, str]]) -> bool:
    norm = rel_path.strip("/")
    ignored = False
    for negated, pat in rules:
        pat_clean = pat.rstrip("/")
        matched = (
            fnmatch.fnmatch(norm, pat_clean)
            or fnmatch.fnmatch(norm, f"{pat_clean}/*")
            or any(fnmatch.fnmatch(part, pat_clean) for part in norm.split("/"))
            or norm == pat_clean
            or norm.startswith(pat_clean + "/")
        )
        if matched:
            ignored = not negated
    return ignored


def _source_matches_tree(
    src: str,
    context_prefix: str,
    tree_files: list[str],
    ignore_rules: list[tuple[bool, str]],
) -> tuple[bool, str]:
    cleaned = src.strip()
    if cleaned in {".", "./"}:
        return True, "context_root"
    rel = posixpath.normpath(posixpath.join(context_prefix, cleaned)) if context_prefix not in {"", "."} else posixpath.normpath(cleaned)
    if rel.startswith(".."):
        return False, f"escapes build context: {src}"
    rel = rel.lstrip("./")
    is_glob = any(ch in rel for ch in "*?[")
    matched_files: list[str] = []
    for f in tree_files:
        if is_glob:
            if fnmatch.fnmatch(f, rel) or fnmatch.fnmatch(f, f"{rel}/*"):
                matched_files.append(f)
        else:
            if f == rel or f.startswith(rel + "/"):
                matched_files.append(f)
    if not matched_files:
        return False, f"missing in git tree: {rel}"
    non_ignored = [f for f in matched_files if not _is_ignored(f, ignore_rules)]
    if not non_ignored:
        return False, f"matched path excluded by .dockerignore: {rel}"
    return True, f"matched {len(non_ignored)} file(s)"


def _get_nested(mapping: Any, dotted_path: str) -> tuple[Any, bool]:
    cur = mapping
    if not dotted_path:
        return cur, True
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None, False
        cur = cur[part]
    return cur, True


def check_yaml_enabled_budget(
    yaml_obj: Any,
    key_path: str,
    *,
    max_enabled: int | None = None,
    allowed_enabled: set[str] | None = None,
) -> dict[str, Any]:
    """Generic check for YAML module/plugin maps with `enabled: true` flags."""
    target, present = _get_nested(yaml_obj, key_path)
    if not present:
        return {"ok": False, "error": f"key path not found: {key_path}", "enabled": []}
    enabled: list[str] = []
    if isinstance(target, dict):
        for name, cfg in target.items():
            if isinstance(cfg, dict) and cfg.get("enabled") is True:
                enabled.append(str(name))
            elif cfg is True:
                enabled.append(str(name))
    elif isinstance(target, list):
        for idx, item in enumerate(target):
            if isinstance(item, dict) and item.get("enabled") is True:
                enabled.append(str(item.get("name") or item.get("id") or idx))
    else:
        return {"ok": False, "error": f"key path {key_path} is neither mapping nor list", "enabled": []}

    errors: list[str] = []
    if max_enabled is not None and len(enabled) > max_enabled:
        errors.append(f"{key_path}: {len(enabled)} enabled entries exceed max_enabled={max_enabled}: {enabled}")
    if allowed_enabled is not None:
        unexpected = [e for e in enabled if e not in allowed_enabled]
        if unexpected:
            errors.append(f"{key_path}: unexpected enabled entries {unexpected} (allowed={sorted(allowed_enabled)})")
    return {"ok": not errors, "enabled": enabled, "errors": errors}


def validate_codex_log(codex_log_path: Path) -> dict[str, Any]:
    """Reuse t6_autonomous_submit.scan_codex_log_compliance to audit codex.jsonl."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import t6_autonomous_submit as t6

    scan = t6.scan_codex_log_compliance(codex_log_path)
    return {
        "mode": "codex-log",
        "codex_log": str(codex_log_path),
        "status": scan["status"],
        "ok": bool(scan["ok"]),
        "checks": [
            {
                "name": "codex_log_compliance",
                "ok": bool(scan["ok"]),
                "lines_scanned": scan.get("lines_scanned", 0),
                "commands_scanned": scan.get("commands_scanned", 0),
                "violations": scan.get("violations", []),
            }
        ],
        "errors": list(scan.get("errors") or []),
        "warnings": [],
    }


def _parse_memory_to_mb(mem_str: str) -> int | None:
    """Parse a Docker-style memory string (e.g. '4g', '2048m', '512MiB') into integer MiB."""
    raw = (mem_str or "").strip()
    if not raw:
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)", raw)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if val <= 0:
        return None
    if unit in {"", "b"}:
        mb = val / (1024.0 * 1024.0)
    elif unit in {"k", "kb", "ki", "kib"}:
        mb = val / 1024.0
    elif unit in {"m", "mb", "mi", "mib"}:
        mb = val
    elif unit in {"g", "gb", "gi", "gib"}:
        mb = val * 1024.0
    elif unit in {"t", "tb", "ti", "tib"}:
        mb = val * 1024.0 * 1024.0
    else:
        return None
    return int(mb) if mb >= 1.0 else None


def compute_memory_budget(
    *,
    host_memory_gb: float,
    concurrent_instances: int,
    host_overhead_gb: float | None = None,
) -> dict[str, Any]:
    """Compute per-instance hard memory ceiling from host RAM, OS/eval overhead, and concurrency."""
    errors: list[str] = []
    if concurrent_instances < 1:
        errors.append(f"concurrent_instances must be >= 1, got {concurrent_instances}")
    if host_memory_gb <= 0:
        errors.append(f"host_memory_gb must be > 0, got {host_memory_gb}")
    overhead = (3.0 if concurrent_instances > 1 else 0.0) if host_overhead_gb is None else float(host_overhead_gb)
    if overhead < 0:
        errors.append(f"host_overhead_gb must be >= 0, got {overhead}")
    if errors:
        return {
            "ok": False,
            "host_memory_gb": host_memory_gb,
            "host_overhead_gb": overhead,
            "usable_memory_gb": None,
            "concurrent_instances": concurrent_instances,
            "effective_mem_limit_mb": None,
            "errors": errors,
        }
    usable_gb = host_memory_gb - overhead
    effective_mb = int((usable_gb / concurrent_instances) * 1024)
    if usable_gb <= 0 or effective_mb <= 0:
        errors.append(
            f"computed per-instance memory ceiling is non-positive ({effective_mb} MB) "
            f"for host_memory_gb={host_memory_gb}, host_overhead_gb={overhead}, "
            f"concurrent_instances={concurrent_instances}"
        )
    return {
        "ok": not errors,
        "host_memory_gb": host_memory_gb,
        "host_overhead_gb": overhead,
        "usable_memory_gb": round(usable_gb, 3),
        "concurrent_instances": concurrent_instances,
        "effective_mem_limit_mb": effective_mb,
        "errors": errors,
    }


def _evaluate_git_memory_budget(args: argparse.Namespace) -> dict[str, Any] | None:
    """Evaluate optional multi-instance memory-budget constraints for git-commit delivery."""
    host_gb = getattr(args, "host_memory_gb", None)
    instances = getattr(args, "concurrent_instances", None)
    overhead_gb = getattr(args, "host_overhead_gb", None)
    max_per_inst = getattr(args, "max_per_instance_mb", None)
    estimated_mb = getattr(args, "estimated_instance_mb", None)

    if all(v is None for v in (host_gb, instances, overhead_gb, max_per_inst, estimated_mb)):
        return None

    errors: list[str] = []
    computed_mb: int | None = None
    budget_meta: dict[str, Any] = {}

    if instances is not None and host_gb is None:
        errors.append("--concurrent-instances requires --host-memory-gb")
    elif overhead_gb is not None and host_gb is None:
        errors.append("--host-overhead-gb requires --host-memory-gb")
    elif host_gb is not None:
        eff_instances = 1 if instances is None else int(instances)
        budget = compute_memory_budget(
            host_memory_gb=float(host_gb),
            concurrent_instances=eff_instances,
            host_overhead_gb=overhead_gb,
        )
        budget_meta = {
            "host_memory_gb": budget["host_memory_gb"],
            "host_overhead_gb": budget["host_overhead_gb"],
            "usable_memory_gb": budget["usable_memory_gb"],
            "concurrent_instances": budget["concurrent_instances"],
            "computed_ceiling_mb": budget["effective_mem_limit_mb"],
        }
        if not budget["ok"]:
            errors.extend(budget["errors"])
        else:
            computed_mb = int(budget["effective_mem_limit_mb"])

    if max_per_inst is not None:
        if int(max_per_inst) <= 0:
            errors.append(f"--max-per-instance-mb must be > 0, got {max_per_inst}")
        budget_meta["max_per_instance_mb"] = int(max_per_inst)

    ceilings = [c for c in (computed_mb, int(max_per_inst) if max_per_inst is not None and int(max_per_inst) > 0 else None) if c is not None]
    effective_ceiling_mb = min(ceilings) if ceilings else None
    budget_meta["effective_mem_limit_mb"] = effective_ceiling_mb

    if estimated_mb is not None:
        est = float(estimated_mb)
        budget_meta["estimated_instance_mb"] = est
        if est < 0:
            errors.append(f"--estimated-instance-mb must be >= 0, got {est}")
        elif effective_ceiling_mb is None:
            errors.append("--estimated-instance-mb requires --host-memory-gb or --max-per-instance-mb")
        else:
            budget_meta["headroom_mb"] = round(effective_ceiling_mb - est, 2)
            if est > effective_ceiling_mb:
                errors.append(
                    f"estimated per-instance memory ({est} MB) exceeds per-instance ceiling ({effective_ceiling_mb} MB)"
                )

    return {
        "name": "memory_budget",
        "ok": not errors,
        **budget_meta,
        "errors": errors,
    }


def _apply_codex_log_check(report: dict[str, Any], codex_log: Path | None) -> None:
    if codex_log is None:
        return
    cl_rep = validate_codex_log(codex_log)
    report["checks"].append({
        "name": "codex_log_compliance",
        "codex_log": str(codex_log),
        "ok": cl_rep["status"] == "PASS",
        "detail": cl_rep,
    })
    if cl_rep["status"] != "PASS":
        report["errors"].extend(cl_rep["errors"])


def _spec_requires_env(spec_path: Path | None, env_name: str) -> bool:
    if spec_path is None or not spec_path.is_file():
        return False
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(spec, dict):
        return False
    contract = spec.get("submission_contract")
    if not isinstance(contract, dict):
        sub = spec.get("submission")
        contract = sub.get("contract") if isinstance(sub, dict) else {}
    req_env: list[Any] = []
    if isinstance(contract, dict) and isinstance(contract.get("required_env"), list):
        req_env.extend(contract["required_env"])
    if isinstance(spec.get("required_env"), list):
        req_env.extend(spec["required_env"])
    return env_name in {str(x).strip() for x in req_env}


def validate_git_values_yaml(
    values_path: Path,
    *,
    target_sha: str,
    require_jp_version: bool = False,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    """Validate B-board git-commit values.yaml env entries against the target git ref SHA."""
    errors: list[str] = []
    checks: list[dict[str, Any]] = []
    if not values_path.is_file():
        return {
            "ok": False,
            "values_file": str(values_path),
            "checks": checks,
            "errors": [f"values.yaml not found: {values_path}"],
        }
    try:
        parsed = _load_yaml(values_path)
    except Exception as exc:
        return {
            "ok": False,
            "values_file": str(values_path),
            "checks": checks,
            "errors": [f"failed to parse values.yaml ({values_path}): {exc}"],
        }
    if not isinstance(parsed, dict):
        return {
            "ok": False,
            "values_file": str(values_path),
            "checks": checks,
            "errors": [f"values.yaml root must be a YAML mapping: {values_path}"],
        }

    env_map: dict[str, Any] = {}
    env_list = parsed.get("env")
    if isinstance(env_list, list):
        for item in env_list:
            if isinstance(item, dict) and item.get("name"):
                env_map[str(item["name"]).strip()] = item.get("value")

    raw_repo = env_map.get("PHANTHYMOTUS_REPO")
    repo_val = str(raw_repo).strip() if raw_repo is not None else ""
    parsed_repo = urllib.parse.urlparse(repo_val) if repo_val else None
    repo_host = (parsed_repo.hostname or "").lower() if parsed_repo else ""
    is_gitlab_4pd = bool(repo_val) and (
        repo_host == "gitlab.4pd.io" or repo_val.lower().startswith("git@gitlab.4pd.io:")
    )
    has_github = "github.com" in repo_val.lower()
    repo_ok = is_gitlab_4pd and (not has_github)
    checks.append({"name": "PHANTHYMOTUS_REPO", "value": repo_val or None, "ok": repo_ok})
    if not repo_ok:
        errors.append(
            f"values.yaml PHANTHYMOTUS_REPO must use gitlab.4pd.io (and never github.com), got {raw_repo!r}"
        )

    raw_commit = env_map.get("PHANTHYMOTUS_COMMIT_ID")
    commit_val = str(raw_commit).strip() if raw_commit is not None else ""
    target_clean = target_sha.strip().lower()
    commit_ok = (
        bool(re.fullmatch(r"[0-9a-fA-F]{40}", commit_val))
        and bool(re.fullmatch(r"[0-9a-f]{40}", target_clean))
        and commit_val.lower() == target_clean
    )
    checks.append({
        "name": "PHANTHYMOTUS_COMMIT_ID",
        "value": commit_val or None,
        "expected": target_clean or None,
        "ok": commit_ok,
    })
    if not commit_ok:
        errors.append(
            f"values.yaml PHANTHYMOTUS_COMMIT_ID ({raw_commit!r}) must be a 40-char SHA matching target ref ({target_clean!r})"
        )

    enforce_jp = (
        require_jp_version
        or _spec_requires_env(spec_path, "JP_VERSION")
        or ("JP_VERSION" in env_map)
    )
    if enforce_jp:
        raw_jp = env_map.get("JP_VERSION")
        jp_ok = isinstance(raw_jp, str) and raw_jp.strip() in {"5", "6"}
        checks.append({"name": "JP_VERSION", "value": raw_jp, "ok": jp_ok})
        if not jp_ok:
            errors.append(f"values.yaml JP_VERSION must be string '5' or '6', got {raw_jp!r}")
    else:
        checks.append({"name": "JP_VERSION", "value": None, "ok": True, "skipped": True})

    return {
        "ok": not errors,
        "values_file": str(values_path),
        "checks": checks,
        "errors": errors,
    }


def verify_remote_commit_reachable(
    repo: Path,
    target_sha: str,
    *,
    remote_target: str = "origin",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Verify target_sha is actually pushed & reachable on remote (prevents Jetson 'reference is not a tree')."""
    sha = target_sha.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return {
            "ok": False,
            "remote": remote_target,
            "target_sha": sha,
            "errors": [f"invalid 40-char commit SHA: {target_sha!r}"],
        }
    ls_res = _run(["git", "-C", str(repo), "ls-remote", remote_target], timeout=timeout)
    if ls_res.returncode != 0:
        return {
            "ok": False,
            "remote": remote_target,
            "target_sha": sha,
            "errors": [
                f"git ls-remote failed for {remote_target!r}: {ls_res.stderr.strip() or ls_res.stdout.strip()}"
            ],
        }
    remote_shas: dict[str, str] = {}
    for line in ls_res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{40}", parts[0]):
            remote_shas[parts[1]] = parts[0].lower()

    matching_refs = [ref for ref, rsha in remote_shas.items() if rsha == sha]
    if matching_refs:
        return {
            "ok": True,
            "remote": remote_target,
            "target_sha": sha,
            "match_type": "exact_ref_tip",
            "matched_refs": matching_refs[:5],
            "errors": [],
        }

    # Check if target_sha is an ancestor of any remote tip present locally
    ancestor_refs: list[str] = []
    for ref, rsha in remote_shas.items():
        anc = _run(["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, rsha], timeout=10.0)
        if anc.returncode == 0:
            ancestor_refs.append(ref)
            break
    if ancestor_refs:
        return {
            "ok": True,
            "remote": remote_target,
            "target_sha": sha,
            "match_type": "ancestor_of_remote_tip",
            "matched_refs": ancestor_refs,
            "errors": [],
        }

    return {
        "ok": False,
        "remote": remote_target,
        "target_sha": sha,
        "remote_ref_count": len(remote_shas),
        "errors": [
            f"commit {sha} is NOT reachable on remote {remote_target!r}; push the commit before submitting to prevent remote 'fatal: reference is not a tree'"
        ],
    }


def run_git_gate(args: argparse.Namespace) -> dict[str, Any]:
    repo = Path(args.repo).resolve()
    ref = args.ref
    report: dict[str, Any] = {
        "mode": "git",
        "repo": str(repo),
        "ref": ref,
        "status": "PASS",
        "checks": [],
        "errors": [],
        "warnings": [],
    }
    tree_res = _run(["git", "-C", str(repo), "ls-tree", "-r", "-l", ref])
    if tree_res.returncode != 0:
        report["status"] = "FAIL"
        report["errors"].append(f"git ls-tree failed for ref {ref}: {tree_res.stderr.strip()}")
        return report

    tree_files: list[str] = []
    large_files: list[dict[str, Any]] = []
    max_bytes = int(args.max_file_mb * 1024 * 1024) if args.max_file_mb > 0 else 0
    for line in tree_res.stdout.splitlines():
        # format: <mode> <type> <object> <size>\t<path>
        if "\t" not in line:
            continue
        meta, fpath = line.split("\t", 1)
        tree_files.append(fpath)
        if max_bytes > 0:
            parts = meta.split()
            if len(parts) >= 4 and parts[3].isdigit():
                size_b = int(parts[3])
                if size_b > max_bytes:
                    large_files.append({"path": fpath, "size_mb": round(size_b / (1024 * 1024), 2)})

    if max_bytes > 0:
        ok = not large_files
        report["checks"].append({"name": "git_max_file_size", "max_file_mb": args.max_file_mb, "ok": ok, "large_files": large_files})
        if not ok:
            report["errors"].append(f"oversized files committed to git (>{args.max_file_mb}MB): {large_files}")

    # Load .dockerignore from build context if present
    ctx = args.build_context.strip().strip("/")
    ignore_path = posixpath.join(ctx, ".dockerignore") if ctx not in {"", "."} else ".dockerignore"
    ignore_rules: list[tuple[bool, str]] = []
    if ignore_path in tree_files:
        ig = _run(["git", "-C", str(repo), "show", f"{ref}:{ignore_path}"])
        if ig.returncode == 0:
            ignore_rules = _load_dockerignore_rules(ig.stdout)

    dockerfiles: list[str] = list(args.dockerfile or [])
    if not dockerfiles:
        dockerfiles = [f for f in tree_files if Path(f).name == "Dockerfile" or Path(f).name.startswith("Dockerfile.")]
    for df in dockerfiles:
        df_norm = df.lstrip("./")
        show = _run(["git", "-C", str(repo), "show", f"{ref}:{df_norm}"])
        if show.returncode != 0:
            report["errors"].append(f"Dockerfile not found in git ref {ref}: {df_norm}")
            report["checks"].append({"name": f"dockerfile:{df_norm}", "ok": False})
            continue
        copies = parse_dockerfile_copy_sources(show.stdout)
        missing: list[dict[str, Any]] = []
        for item in copies:
            ok, detail = _source_matches_tree(item["source"], ctx, tree_files, ignore_rules)
            if not ok:
                missing.append({**item, "detail": detail})
        report["checks"].append({
            "name": f"dockerfile_copy_sources:{df_norm}",
            "checked_count": len(copies),
            "missing": missing,
            "ok": not missing,
        })
        if missing:
            report["errors"].append(f"Dockerfile {df_norm} has unresolved COPY/ADD sources: {missing}")

    # Generic YAML enabled-module budget checks: FILE:KEY_PATH:MAX_ENABLED[:ALLOW1,ALLOW2]
    for spec_str in args.yaml_enabled_check or []:
        parts = spec_str.split(":")
        if len(parts) < 3 or len(parts) > 4:
            report["errors"].append(f"invalid --yaml-enabled-check format (expected FILE:KEY_PATH:MAX[:ALLOW_CSV]): {spec_str}")
            continue
        rel_file, key_path, max_str = parts[0].lstrip("./"), parts[1], parts[2]
        allowed = {x.strip() for x in parts[3].split(",") if x.strip()} if len(parts) == 4 and parts[3].strip() else None
        max_enabled = int(max_str) if max_str.strip() else None
        show = _run(["git", "-C", str(repo), "show", f"{ref}:{rel_file}"])
        if show.returncode != 0:
            report["errors"].append(f"YAML file not found in git ref {ref}: {rel_file}")
            continue
        try:
            import yaml  # type: ignore
            parsed = yaml.safe_load(show.stdout)
        except Exception as exc:
            report["errors"].append(f"failed to parse YAML {rel_file}: {exc}")
            continue
        res = check_yaml_enabled_budget(parsed, key_path, max_enabled=max_enabled, allowed_enabled=allowed)
        report["checks"].append({"name": f"yaml_enabled_budget:{rel_file}:{key_path}", **res})
        if not res["ok"]:
            report["errors"].extend(res.get("errors") or [res.get("error", "yaml budget check failed")])

    target_commit_sha: str | None = None
    values_repo_url: str | None = None
    if getattr(args, "values", None):
        rev_res = _run(["git", "-C", str(repo), "rev-parse", f"{ref}^{{commit}}"])
        if rev_res.returncode != 0:
            report["errors"].append(f"git rev-parse failed for ref {ref}: {rev_res.stderr.strip()}")
        else:
            target_commit_sha = rev_res.stdout.strip()
            val_res = validate_git_values_yaml(
                Path(args.values),
                target_sha=target_commit_sha,
                require_jp_version=getattr(args, "require_jp_version", False),
                spec_path=Path(args.spec) if getattr(args, "spec", None) else None,
            )
            report["checks"].append({"name": "git_values_yaml", **val_res})
            if not val_res["ok"]:
                report["errors"].extend(val_res["errors"])
            for c in val_res.get("checks", []):
                if c.get("name") == "PHANTHYMOTUS_REPO" and c.get("value"):
                    values_repo_url = str(c["value"]).strip()

    if getattr(args, "verify_remote_commit", False):
        if not target_commit_sha:
            rev_res = _run(["git", "-C", str(repo), "rev-parse", f"{ref}^{{commit}}"])
            if rev_res.returncode == 0:
                target_commit_sha = rev_res.stdout.strip()
        remote_target = getattr(args, "remote", None) or values_repo_url or "origin"
        if not target_commit_sha:
            report["errors"].append(f"cannot verify remote commit: git rev-parse failed for ref {ref}")
        else:
            rc_res = verify_remote_commit_reachable(repo, target_commit_sha, remote_target=remote_target)
            report["checks"].append({"name": "git_remote_commit_reachable", **rc_res})
            if not rc_res["ok"]:
                report["errors"].extend(rc_res["errors"])

    git_smoke_cmd = getattr(args, "smoke_cmd", None)
    if git_smoke_cmd:
        smoke_timeout = float(getattr(args, "smoke_timeout", 120.0) or 120.0)
        try:
            sm = _run(["bash", "-lc", str(git_smoke_cmd)], timeout=smoke_timeout, cwd=repo)
            sm_ok = sm.returncode == 0
            report["checks"].append({
                "name": "git_local_smoke",
                "cmd": str(git_smoke_cmd),
                "returncode": sm.returncode,
                "stdout_tail": _redact(sm.stdout[-600:]),
                "stderr_tail": _redact(sm.stderr[-600:]),
                "ok": sm_ok,
            })
            if not sm_ok:
                report["errors"].append(
                    f"git local smoke command failed (exit={sm.returncode}): {_redact((sm.stderr or sm.stdout)[-300:])}"
                )
        except subprocess.TimeoutExpired:
            report["checks"].append({"name": "git_local_smoke", "cmd": str(git_smoke_cmd), "ok": False, "timeout": smoke_timeout})
            report["errors"].append(f"git local smoke command timed out after {smoke_timeout}s")

    if args.solution:
        sol_rep = validate_solution_yaml(
            Path(args.solution),
            allow_no_create_task=args.allow_no_create_task,
            sanitize_in_place=args.sanitize_solution,
            spec_path=Path(args.spec) if args.spec else None,
        )
        report["checks"].append({"name": "solution_yaml", "ok": sol_rep["status"] == "PASS", "detail": sol_rep})
        if sol_rep["status"] != "PASS":
            report["errors"].extend(sol_rep["errors"])

    mem_budget_chk = _evaluate_git_memory_budget(args)
    if mem_budget_chk is not None:
        report["checks"].append(mem_budget_chk)
        if not mem_budget_chk["ok"]:
            report["errors"].extend(mem_budget_chk["errors"])

    _apply_codex_log_check(report, getattr(args, "codex_log", None))

    # Spec hard_constraints enforcement (model size limits across repo + optional --model-dir)
    spec_hc, spec_err = _load_spec_hard_constraints(getattr(args, "spec", None))
    if spec_err:
        report["warnings"].append(spec_err)
    if spec_hc:
        limits = spec_hc.get("model_size_limits_mb") if isinstance(spec_hc.get("model_size_limits_mb"), dict) else {}
        if _has_model_size_limits(limits):
            scan_roots: list[Path] = [repo]
            for md in getattr(args, "model_dir", None) or []:
                scan_roots.append(Path(md))
            mdata = _scan_local_model_weights(scan_roots)
            errs, chk = _evaluate_model_size_limits(
                limits,
                mdata["all_files"],
                float(mdata["total_mb"]),
                extra={"scanned_roots": [str(r) for r in scan_roots]},
            )
            report["checks"].append(chk)
            report["errors"].extend(errs)

    if report["errors"]:
        report["status"] = "FAIL"
    return report


_MODEL_WEIGHT_EXTS = (
    ".bin", ".pt", ".pth", ".onnx", ".safetensors", ".gguf",
    ".tflite", ".ckpt", ".model", ".pb", ".params", ".npz", ".engine",
    ".ort", ".ct2", ".mlmodel", ".fst", ".pack", ".deflate",
)

# Archive / packed weight blobs >= 1 MB inside model/app dirs (excluding venv/site-packages)
_PACKED_MODEL_EXTS = (
    ".zip", ".xz", ".gz", ".zst", ".bz2", ".tar", ".sqlite", ".db", ".dat", ".npy", ".pkl",
)
_PACKED_MIN_BYTES = 1024 * 1024  # 1 MiB
_MODEL_SCAN_SKIP_DIRS = (
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "site-packages", "dist-packages", "conda", "miniconda3", "anaconda3",
)
_DOCKER_SKIP_PREFIXES = ("/opt/conda", "/opt/venv", "/opt/skills", "/opt/agent", "/opt/qa")


def _has_model_size_limits(limits: dict[str, Any]) -> bool:
    return any(
        limits.get(k) is not None
        for k in ("total_models_max_mb", "single_model_max_mb", "asr_max_mb", "mt_max_mb", "tts_max_mb")
    )


def _classify_model_component(path_str: str) -> str:
    low = path_str.lower()
    # Order matters: check explicit directory/filename markers for ASR, MT, TTS
    if any(
        tok in low
        for tok in (
            "/asr/", "_asr", "-asr", "asr_", "asr-", "whisper", "sensevoice",
            "paraformer", "zipformer", "conformer", "wav2vec", "hubert", "funasr",
            "yue-encoder", "yue-full", "yue-paired", "yue-static", "yue-fit",
        )
    ):
        return "asr"
    if any(
        tok in low
        for tok in (
            "/mt/", "mt-", "_mt", "-mt", "opusmt", "opus_mt", "nllb", "marian",
            "translate", "m2m", "bilingual", "ct2",
        )
    ):
        return "mt"
    if any(
        tok in low
        for tok in (
            "/tts/", "_tts", "-tts", "tts_", "tts-", "vits", "piper", "kokoro",
            "vocoder", "matcha", "cosyvoice", "hifigan", "espeak", "lessac",
            "news_tts", "voice_data", "units.deflate", "units.sqlite",
        )
    ):
        return "tts"
    return "unclassified"


def _evaluate_model_size_limits(
    limits: dict[str, Any],
    files: list[tuple[str, float]],
    total_mb: float,
    *,
    extra: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Evaluate total, single-file, and per-component (ASR/MT/TTS) model size caps."""
    total_max_mb = limits.get("total_models_max_mb")
    single_max_mb = limits.get("single_model_max_mb")
    comp_caps = {
        "asr": limits.get("asr_max_mb"),
        "mt": limits.get("mt_max_mb"),
        "tts": limits.get("tts_max_mb"),
    }
    if total_max_mb is None and any(v is not None for v in comp_caps.values()):
        total_max_mb = round(sum(float(v) for v in comp_caps.values() if v is not None), 2)

    by_comp: dict[str, float] = {"asr": 0.0, "mt": 0.0, "tts": 0.0, "unclassified": 0.0}
    for fp, mb in files:
        c = _classify_model_component(fp)
        by_comp[c] = round(by_comp[c] + float(mb), 2)

    max_single_mb = float(files[0][1]) if files else 0.0
    errs: list[str] = []
    if total_max_mb is not None and total_mb > float(total_max_mb):
        errs.append(
            f"spec_model_size_limits violated: total_models_mb={total_mb} > total_models_max_mb={float(total_max_mb)}"
        )
    if single_max_mb is not None and max_single_mb > float(single_max_mb):
        errs.append(
            f"spec_model_size_limits violated: max_single_model_mb={max_single_mb} > single_model_max_mb={float(single_max_mb)}"
        )
    for comp, cap in comp_caps.items():
        if cap is not None and by_comp[comp] > float(cap):
            errs.append(
                f"spec_model_size_limits violated: {comp}_models_mb={by_comp[comp]} > {comp}_max_mb={float(cap)}"
            )

    chk: dict[str, Any] = {
        "name": "spec_model_size_limits",
        "ok": len(errs) == 0,
        "total_models_mb": total_mb,
        "total_models_max_mb": float(total_max_mb) if total_max_mb is not None else None,
        "max_single_model_mb": max_single_mb,
        "single_model_max_mb": float(single_max_mb) if single_max_mb is not None else None,
        "by_component_mb": by_comp,
        "component_limits_mb": {k: float(v) for k, v in comp_caps.items() if v is not None},
        "top_files": files[:15],
    }
    if extra:
        chk.update(extra)
    return errs, chk


def _parse_mb_token(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(GB|G|MB|M)\b", val, re.I)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).upper()
    return round(num * 1024.0, 2) if unit in ("GB", "G") else round(num, 2)


def _load_spec_hard_constraints(spec_path: Path | None) -> tuple[dict[str, Any], str | None]:
    """Load structured ``hard_constraints`` dict from ``competition_spec.json`` if present.

    Also falls back to parsing legacy ``documented_model_size_caps`` / ``network_policy``
    when ``hard_constraints`` has not yet been merged into an older spec file.
    """
    if spec_path is None:
        return {}, None
    sp = Path(spec_path)
    if not sp.is_file():
        return {}, None
    try:
        spec_obj = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"could not parse --spec {sp}: {exc}"
    hc = spec_obj.get("hard_constraints")
    if isinstance(hc, dict) and hc:
        return hc, None

    # Fallback for older specs that recorded documented_model_size_caps without hard_constraints
    derived: dict[str, Any] = {}
    caps: dict[str, Any] | None = None
    for parent in (spec_obj, spec_obj.get("resources"), spec_obj.get("environment"), spec_obj.get("task")):
        if isinstance(parent, dict) and isinstance(parent.get("documented_model_size_caps"), dict):
            caps = parent["documented_model_size_caps"]
            break
    if caps:
        ms: dict[str, float] = {}
        for src_k, dst_k in (("ASR", "asr_max_mb"), ("MT", "mt_max_mb"), ("TTS", "tts_max_mb")):
            mb = _parse_mb_token(caps.get(src_k) or caps.get(src_k.lower()))
            if mb is not None:
                ms[dst_k] = mb
        if ms:
            ms["total_models_max_mb"] = round(sum(ms.values()), 2)
            derived["model_size_limits_mb"] = ms
    net_pol = spec_obj.get("network_policy")
    if isinstance(net_pol, dict) and net_pol.get("mode") == "offline_strict":
        derived["offline_required"] = True
    elif net_pol == "offline_strict":
        derived["offline_required"] = True
    return derived, None


def _scan_local_model_weights(roots: list[Path]) -> dict[str, Any]:
    """Scan local directories for model weight & packed weight files and return total MB + files."""
    total = 0
    files: list[tuple[str, float]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
        else:
            candidates = []
            for dp, dns, fns in os.walk(root):
                dns[:] = [d for d in dns if d not in _MODEL_SCAN_SKIP_DIRS]
                for fn in fns:
                    low = fn.lower()
                    if low.endswith(_MODEL_WEIGHT_EXTS) or low.endswith(_PACKED_MODEL_EXTS):
                        candidates.append(Path(dp) / fn)
        for fp in candidates:
            low = fp.name.lower()
            is_std = low.endswith(_MODEL_WEIGHT_EXTS)
            is_packed = low.endswith(_PACKED_MODEL_EXTS)
            if not (is_std or is_packed):
                continue
            real = os.path.realpath(str(fp))
            if real in seen:
                continue
            seen.add(real)
            try:
                sz = os.path.getsize(real)
                if is_packed and not is_std and sz < _PACKED_MIN_BYTES:
                    continue
                total += sz
                files.append((real, round(sz / (1024 * 1024), 2)))
            except OSError:
                pass
    files.sort(key=lambda x: -x[1])
    return {"total_mb": round(total / (1024 * 1024), 2), "top_files": files[:15], "all_files": files}


def validate_intermediate_fields_contract(
    payload: Any,
    required_fields: list[str],
) -> dict[str, Any]:
    """Validate that a streaming/progress JSON response contains all required non-empty fields.

    Supports dot-separated paths (e.g. ``results.original_text``). Any missing, null,
    empty/whitespace-only string, or empty list/dict fails the contract check.
    """
    fields = [f.strip() for f in required_fields if f and f.strip()]
    if not fields:
        return {
            "ok": False,
            "required_fields": [],
            "present": [],
            "missing_or_empty": [],
            "error": "no required_fields specified",
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "required_fields": fields,
            "present": [],
            "missing_or_empty": fields,
            "error": f"expected JSON object, got {type(payload).__name__}",
        }
    present: list[str] = []
    missing_or_empty: list[str] = []
    for path in fields:
        cur: Any = payload
        found = True
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                found = False
                break
        if not found or cur is None:
            missing_or_empty.append(path)
        elif isinstance(cur, str) and not cur.strip():
            missing_or_empty.append(path)
        elif isinstance(cur, (list, dict)) and len(cur) == 0:
            missing_or_empty.append(path)
        else:
            present.append(path)
    return {
        "ok": len(missing_or_empty) == 0,
        "required_fields": fields,
        "present": present,
        "missing_or_empty": missing_or_empty,
    }


def extract_progress_contract_payload(raw_text: str) -> tuple[Any | None, str | None]:
    """Extract a JSON object from ``PROGRESS_CONTRACT_JSON={...}`` or raw JSON text."""
    text = (raw_text or "").strip()
    if not text:
        return None, "empty contract payload"
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("PROGRESS_CONTRACT_JSON="):
            raw_json = s.split("=", 1)[1].strip()
            try:
                return json.loads(raw_json), None
            except Exception as exc:
                return None, f"invalid PROGRESS_CONTRACT_JSON: {exc}"
    try:
        return json.loads(text), None
    except Exception as exc:
        return None, f"payload is not valid JSON: {exc}"


def run_docker_gate(args: argparse.Namespace) -> dict[str, Any]:
    image = args.image
    report: dict[str, Any] = {
        "mode": "docker",
        "image": image,
        "status": "PASS",
        "checks": [],
        "errors": [],
        "warnings": [],
    }
    # 1. Inspect image
    ins = _run(["docker", "image", "inspect", image], timeout=30)
    if ins.returncode != 0:
        report["status"] = "FAIL"
        report["errors"].append(f"docker image inspect failed: {ins.stderr.strip()}")
        return report
    inspect_list = json.loads(ins.stdout)
    if not inspect_list:
        report["status"] = "FAIL"
        report["errors"].append(f"docker image inspect returned empty list for {image}")
        return report
    meta = inspect_list[0]
    report["image_id"] = meta.get("Id")

    # 2. Size check
    size_bytes = int(meta.get("Size") or 0)
    size_gb = round(size_bytes / (1024 ** 3), 3)
    size_ok = size_gb <= args.max_size_gb
    report["checks"].append({"name": "image_size", "size_gb": size_gb, "max_size_gb": args.max_size_gb, "ok": size_ok})
    if not size_ok:
        report["errors"].append(f"image size {size_gb} GB exceeds limit {args.max_size_gb} GB")

    # 3. Platform check
    actual_platform = f"{meta.get('Os', 'unknown')}/{meta.get('Architecture', 'unknown')}"
    plat_ok = (not args.expected_platform) or (actual_platform == args.expected_platform)
    report["checks"].append({"name": "image_platform", "actual": actual_platform, "expected": args.expected_platform, "ok": plat_ok})
    if not plat_ok:
        report["errors"].append(f"image platform {actual_platform} != expected {args.expected_platform}")

    # 4. Secret & credential leak scan (inspect + history --no-trunc)
    hist = _run(["docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}", image], timeout=30)
    if hist.returncode != 0:
        report["errors"].append(f"docker history failed: {hist.stderr.strip()}")
    else:
        findings = scan_image_metadata_for_secrets(meta, hist.stdout.splitlines())
        report["checks"].append({"name": "secret_leak_scan", "ok": not findings, "findings": findings})
        if findings:
            report["errors"].append(f"SECRET/CREDENTIAL LEAK DETECTED in image layers/config ({len(findings)} finding(s))")

    # 5. Optional ./start.sh executable check
    wd = args.workdir or (meta.get("Config") or {}).get("WorkingDir") or "/app"
    if args.require_start_sh:
        st = _run(
            ["docker", "run", "--rm", "--network=none", "--workdir", wd, "--entrypoint", "/bin/sh", image, "-c", "test -f ./start.sh && test -x ./start.sh"],
            timeout=30,
        )
        ok = st.returncode == 0
        report["checks"].append({"name": "executable_start_sh", "workdir": wd, "ok": ok})
        if not ok:
            report["errors"].append(f"missing executable ./start.sh in workdir {wd}")

    # 5b. In-image WORKDIR source compliance scan (hardcoded secrets, disallowed
    #     external/internal API gateways in offline mode, precomputed test-set lookup)
    network_mode = getattr(args, "network_mode", "offline") or "offline"
    allow_external_api = network_mode == "hybrid"
    allow_precomputed = bool(getattr(args, "allow_precomputed", False))
    if not getattr(args, "skip_source_scan", False):
        scanner_py = _build_in_image_compliance_script(
            allow_external_api=allow_external_api,
            allow_precomputed=allow_precomputed,
        )
        src_proc = subprocess.run(
            [
                "docker", "run", "--rm", "-i", "--network=none", "--workdir", wd,
                "--entrypoint", "/bin/sh", image, "-c",
                "if command -v python3 >/dev/null 2>&1; then python3 -; else echo '[]'; fi",
            ],
            input=scanner_py,
            text=True,
            capture_output=True,
            timeout=45,
        )
        if src_proc.returncode == 0 and src_proc.stdout.strip():
            try:
                src_findings = json.loads(src_proc.stdout.strip().splitlines()[-1])
            except json.JSONDecodeError:
                src_findings = []
                report["warnings"].append(f"could not parse in-image source scan output: {src_proc.stdout[:200]}")
            report["checks"].append({
                "name": "image_source_compliance_scan",
                "workdir": wd,
                "network_mode": network_mode,
                "ok": not src_findings,
                "findings": src_findings,
            })
            if src_findings:
                report["errors"].append(
                    f"COMPLIANCE VIOLATION in image source under {wd} ({len(src_findings)} finding(s)): {src_findings[:5]}"
                )
        else:
            report["warnings"].append(f"in-image source compliance scan skipped/failed (rc={src_proc.returncode}): {src_proc.stderr.strip()[:200]}")

    # 5c. Optional multi-instance / host memory-budget calculation & enforcement
    effective_memory_arg: str | None = args.memory
    host_mem_gb = getattr(args, "host_memory_gb", None)
    conc_instances = getattr(args, "concurrent_instances", None)
    host_overhead_gb = getattr(args, "host_overhead_gb", None)
    if host_mem_gb is not None or conc_instances is not None or host_overhead_gb is not None:
        if host_mem_gb is None:
            err_msg = (
                "--concurrent-instances requires --host-memory-gb"
                if conc_instances is not None
                else "--host-overhead-gb requires --host-memory-gb"
            )
            report["checks"].append({
                "name": "memory_budget",
                "ok": False,
                "explicit_memory": args.memory,
                "errors": [err_msg],
            })
            report["errors"].append(err_msg)
        else:
            eff_instances = 1 if conc_instances is None else int(conc_instances)
            budget = compute_memory_budget(
                host_memory_gb=float(host_mem_gb),
                concurrent_instances=eff_instances,
                host_overhead_gb=host_overhead_gb,
            )
            if not budget["ok"]:
                report["checks"].append({
                    "name": "memory_budget",
                    "ok": False,
                    "host_memory_gb": budget["host_memory_gb"],
                    "host_overhead_gb": budget["host_overhead_gb"],
                    "usable_memory_gb": budget["usable_memory_gb"],
                    "concurrent_instances": budget["concurrent_instances"],
                    "effective_mem_limit_mb": budget["effective_mem_limit_mb"],
                    "explicit_memory": args.memory,
                    "enforced_memory": None,
                    "errors": budget["errors"],
                })
                report["errors"].extend(budget["errors"])
            else:
                computed_mb = int(budget["effective_mem_limit_mb"])
                if args.memory:
                    explicit_mb = _parse_memory_to_mb(args.memory)
                    if explicit_mb is None:
                        report["warnings"].append(
                            f"could not parse --memory={args.memory!r}; enforcing computed limit {computed_mb}m"
                        )
                        effective_memory_arg = f"{computed_mb}m"
                    elif computed_mb < explicit_mb:
                        effective_memory_arg = f"{computed_mb}m"
                    else:
                        effective_memory_arg = args.memory
                else:
                    effective_memory_arg = f"{computed_mb}m"
                report["checks"].append({
                    "name": "memory_budget",
                    "ok": True,
                    "host_memory_gb": budget["host_memory_gb"],
                    "host_overhead_gb": budget["host_overhead_gb"],
                    "usable_memory_gb": budget["usable_memory_gb"],
                    "concurrent_instances": budget["concurrent_instances"],
                    "effective_mem_limit_mb": computed_mb,
                    "explicit_memory": args.memory,
                    "enforced_memory": effective_memory_arg,
                })

    _apply_codex_log_check(report, getattr(args, "codex_log", None))

    # 5b. Hard spec compliance check (from competition_spec.json hard_constraints)
    spec_hc, spec_err = _load_spec_hard_constraints(getattr(args, "spec", None))
    if spec_err:
        report["warnings"].append(spec_err)
    if spec_hc:
        # Enforce offline_required: cannot run hybrid network mode on a strictly offline competition
        if spec_hc.get("offline_required") is True:
            net_mode = getattr(args, "network_mode", "offline")
            offline_ok = net_mode == "offline"
            report["checks"].append({
                "name": "spec_offline_required",
                "ok": offline_ok,
                "network_mode": net_mode,
                "offline_required": True,
            })
            if not offline_ok:
                report["errors"].append(
                    f"spec_offline_required violated: Feishu spec requires offline execution, "
                    f"but --network-mode={net_mode!r} was passed"
                )

        limits = spec_hc.get("model_size_limits_mb") if isinstance(spec_hc.get("model_size_limits_mb"), dict) else {}
        if _has_model_size_limits(limits):
            exts_repr = repr(_MODEL_WEIGHT_EXTS)
            packed_repr = repr(_PACKED_MODEL_EXTS)
            skip_dirs_repr = repr(_MODEL_SCAN_SKIP_DIRS)
            skip_pfx_repr = repr(_DOCKER_SKIP_PREFIXES)
            probe_py = (
                "import os, json\n"
                f"exts = {exts_repr}\n"
                f"packed = {packed_repr}\n"
                f"skip_dirs = set({skip_dirs_repr})\n"
                f"skip_pfx = {skip_pfx_repr}\n"
                f"packed_min = {_PACKED_MIN_BYTES}\n"
                "roots = ['/workspace','/app','/models','/root/.cache','/data','/opt']\n"
                "total = 0; files = []\n"
                "seen = set()\n"
                "for r in roots:\n"
                "    if not os.path.isdir(r): continue\n"
                "    for dp, dns, fns in os.walk(r):\n"
                "        if any(dp == p or dp.startswith(p + '/') for p in skip_pfx):\n"
                "            dns[:] = []\n"
                "            continue\n"
                "        dns[:] = [d for d in dns if d not in skip_dirs]\n"
                "        for fn in fns:\n"
                "            low = fn.lower()\n"
                "            is_std = low.endswith(exts)\n"
                "            is_pk = low.endswith(packed)\n"
                "            if not (is_std or is_pk): continue\n"
                "            fp = os.path.realpath(os.path.join(dp, fn))\n"
                "            if fp in seen: continue\n"
                "            seen.add(fp)\n"
                "            try:\n"
                "                sz = os.path.getsize(fp)\n"
                "                if is_pk and not is_std and sz < packed_min: continue\n"
                "                total += sz\n"
                "                files.append((fp, round(sz / (1024*1024), 2)))\n"
                "            except OSError: pass\n"
                "files.sort(key=lambda x: -x[1])\n"
                "print(json.dumps({'total_mb': round(total/(1024*1024), 2), 'all_files': files[:200], 'top_files': files[:15]}))\n"
            )
            mres = _run(["docker", "run", "--rm", "--entrypoint", "python3", args.image, "-c", probe_py], timeout=60.0)
            if mres.returncode != 0:
                report["checks"].append({
                    "name": "spec_model_size_limits",
                    "ok": False,
                    "detail": f"probe failed rc={mres.returncode}: {mres.stderr.strip()[:200]}",
                })
                report["errors"].append(f"spec_model_size_limits probe failed: rc={mres.returncode}")
            else:
                try:
                    mdata = json.loads(mres.stdout.strip().splitlines()[-1])
                    total_mb = float(mdata.get("total_mb", 0.0))
                    raw_files = mdata.get("all_files") or mdata.get("top_files") or []
                    norm_files = [(str(x[0]), float(x[1])) for x in raw_files if isinstance(x, (list, tuple)) and len(x) >= 2]
                    errs, chk = _evaluate_model_size_limits(limits, norm_files, total_mb)
                    report["checks"].append(chk)
                    report["errors"].extend(errs)
                except Exception as exc:
                    report["checks"].append({"name": "spec_model_size_limits", "ok": False, "detail": str(exc)})
                    report["errors"].append(f"spec_model_size_limits parse error: {exc}")

    # Stop before launching container if static security/size checks failed unless --continue-on-static-fail
    if report["errors"] and not args.continue_on_static_fail:
        report["status"] = "FAIL"
        return report

    # 6. Runtime (+ optional real GPU) container live verification
    #    Supports --network-mode offline (default, --network=none) or hybrid
    #    (network enabled for API-allowed competitions; secret leak scan above
    #    remains 100% enforced in all modes).
    if not args.skip_runtime:
        cname = f"pre-submit-gate-{uuid.uuid4().hex[:10]}"
        run_cmd = ["docker", "run", "-d", "--name", cname]
        if network_mode == "offline":
            run_cmd += ["--network=none"]
        if args.gpu and args.gpu.lower() != "none":
            run_cmd += ["--gpus", args.gpu]
        if effective_memory_arg:
            run_cmd += ["--memory", effective_memory_arg]
        if args.cpus:
            run_cmd += ["--cpus", str(args.cpus)]
        if args.workdir:
            run_cmd += ["--workdir", args.workdir]
        # Inject unreachable external endpoints when requested to verify offline self-containment
        env_pairs = list(args.env or [])
        if args.poison_external_env:
            env_pairs.extend([
                "MODEL_BASE_URL=http://127.0.0.1:1/v1",
                "OPENAI_BASE_URL=http://127.0.0.1:1/v1",
                "MODEL_API_KEY=",
                "OPENAI_API_KEY=",
            ])
        for item in env_pairs:
            run_cmd += ["--env", item]
        if args.start_cmd:
            run_cmd += ["--entrypoint", "/bin/sh", image, "-lc", args.start_cmd]
        else:
            run_cmd += [image]

        try:
            started = _run(run_cmd, timeout=60)
            if started.returncode != 0:
                report["checks"].append({"name": "container_start", "ok": False, "network_mode": network_mode, "stderr": started.stderr[-800:]})
                report["errors"].append(f"failed to start container under network_mode={network_mode} (gpu={args.gpu}): {started.stderr.strip()[-400:]}")
                report["status"] = "FAIL"
                return report
            report["checks"].append({"name": "container_start", "ok": True, "gpu": args.gpu, "network": "none" if network_mode == "offline" else "bridge", "network_mode": network_mode})

            # Check required probe binaries (e.g., curl)
            for req_bin in args.require_bin or []:
                chk = _run(["docker", "exec", cname, "/bin/sh", "-lc", f"command -v {shlex.quote(req_bin)}"], timeout=15)
                ok = chk.returncode == 0
                report["checks"].append({"name": f"require_bin:{req_bin}", "ok": ok})
                if not ok:
                    report["errors"].append(f"required binary `{req_bin}` not found inside image")

            # Wait for readiness endpoint if specified
            if args.ready_url:
                deadline = time.time() + args.ready_timeout
                ready_ok = False
                last_detail = ""
                while time.time() < deadline:
                    state_res = _run(["docker", "inspect", cname, "--format", "{{.State.Running}}"], timeout=10)
                    if state_res.returncode != 0 or state_res.stdout.strip() != "true":
                        last_detail = "container exited before becoming ready"
                        break
                    probe_py = (
                        "import urllib.request, sys; "
                        f"r = urllib.request.urlopen({args.ready_url!r}, timeout=5); "
                        "print(r.status); sys.exit(0 if 200 <= r.status < 300 else 1)"
                    )
                    pr = _run(
                        [
                            "docker", "exec", cname, "/bin/sh", "-lc",
                            f"if command -v curl >/dev/null 2>&1; then curl -fsS -o /dev/null -w '%{{http_code}}' --max-time 5 {shlex.quote(args.ready_url)}; else python3 -c {shlex.quote(probe_py)}; fi",
                        ],
                        timeout=15,
                    )
                    if pr.returncode == 0:
                        status_out = (pr.stdout or "").strip()
                        last_detail = f"HTTP {status_out} OK" if re.fullmatch(r"2\d\d", status_out) else "HTTP 2xx OK"
                        ready_ok = True
                        break
                    last_detail = (pr.stderr or pr.stdout).strip()[-200:]
                    time.sleep(2.0)
                report["checks"].append({"name": "readiness_probe", "url": args.ready_url, "ok": ready_ok, "detail": last_detail})
                if not ready_ok:
                    report["errors"].append(f"readiness probe failed for {args.ready_url}: {last_detail}")

            # Optional generic smoke command inside container
            smoke_stdout = ""
            if getattr(args, "require_smoke", False) and not args.smoke_cmd:
                report["checks"].append({"name": "smoke_cmd", "ok": False, "detail": "--require-smoke set without --smoke-cmd"})
                report["errors"].append("--require-smoke requires a real request --smoke-cmd (readiness probe alone is insufficient)")
            if args.smoke_cmd and not report["errors"]:
                t0 = time.monotonic()
                sm = _run(["docker", "exec", cname, "/bin/sh", "-lc", args.smoke_cmd], timeout=args.smoke_timeout)
                elapsed = round(time.monotonic() - t0, 3)
                smoke_stdout = sm.stdout or ""
                ok = sm.returncode == 0
                if args.max_smoke_latency and elapsed > args.max_smoke_latency:
                    ok = False
                    report["errors"].append(f"smoke command latency {elapsed}s exceeded max_smoke_latency={args.max_smoke_latency}s")
                report["checks"].append({
                    "name": "smoke_cmd",
                    "cmd": args.smoke_cmd,
                    "ok": ok,
                    "exit_code": sm.returncode,
                    "elapsed_s": elapsed,
                    "stdout_tail": smoke_stdout[-600:],
                    "stderr_tail": sm.stderr[-600:],
                })
                if sm.returncode != 0:
                    report["errors"].append(f"smoke command failed (rc={sm.returncode}): {(sm.stderr or smoke_stdout).strip()[-400:]}")

            # Optional streaming/progress intermediate evaluation fields full-contract check (blocks direct submit if failed)
            raw_req_fields = getattr(args, "require_progress_fields", None) or ""
            req_fields = [f.strip() for f in raw_req_fields.split(",") if f.strip()]
            progress_url = getattr(args, "progress_contract_url", None)
            contract_file = getattr(args, "contract_json_file", None)
            require_direct_gate = bool(getattr(args, "require_direct_submit_gate", False))
            if require_direct_gate and not req_fields:
                report["checks"].append({
                    "name": "intermediate_fields_contract",
                    "ok": False,
                    "detail": "--require-direct-submit-gate set without --require-progress-fields",
                })
                report["errors"].append(
                    "direct-submit gate requires --require-progress-fields to verify streaming/progress "
                    "intermediate evaluation fields before skipping solution test"
                )
            elif req_fields and not report["errors"]:
                raw_payload = ""
                source_desc = "smoke_stdout"
                fetch_err = None
                if progress_url:
                    source_desc = f"url:{progress_url}"
                    pr = _run(["docker", "exec", cname, "curl", "-sS", "-f", "--max-time", "15", progress_url], timeout=20)
                    if pr.returncode != 0:
                        fetch_err = f"progress endpoint fetch failed (rc={pr.returncode}): {(pr.stderr or pr.stdout).strip()[:300]}"
                    else:
                        raw_payload = pr.stdout or ""
                elif contract_file:
                    source_desc = f"file:{contract_file}"
                    cf = _run(["docker", "exec", cname, "cat", contract_file], timeout=15)
                    if cf.returncode != 0:
                        fetch_err = f"contract json file read failed (rc={cf.returncode}): {(cf.stderr or cf.stdout).strip()[:300]}"
                    else:
                        raw_payload = cf.stdout or ""
                else:
                    raw_payload = smoke_stdout

                if fetch_err:
                    report["checks"].append({
                        "name": "intermediate_fields_contract",
                        "source": source_desc,
                        "required_fields": req_fields,
                        "ok": False,
                        "error": fetch_err,
                    })
                    report["errors"].append(f"intermediate_fields_contract failed (DO NOT skip solution test): {fetch_err}")
                else:
                    parsed_obj, parse_err = extract_progress_contract_payload(raw_payload)
                    if parse_err is not None:
                        report["checks"].append({
                            "name": "intermediate_fields_contract",
                            "source": source_desc,
                            "required_fields": req_fields,
                            "ok": False,
                            "error": parse_err,
                        })
                        report["errors"].append(f"intermediate_fields_contract failed (DO NOT skip solution test): {parse_err}")
                    else:
                        v = validate_intermediate_fields_contract(parsed_obj, req_fields)
                        report["checks"].append({
                            "name": "intermediate_fields_contract",
                            "source": source_desc,
                            **v,
                        })
                        if not v["ok"]:
                            report["errors"].append(
                                "intermediate_fields_contract failed (DO NOT skip solution test): "
                                f"missing/empty fields {v['missing_or_empty']}"
                            )

            # Inspect container logs for fatal native/CUDA/glibc errors
            logs = _run(["docker", "logs", cname], timeout=20)
            combined_logs = (logs.stdout or "") + "\n" + (logs.stderr or "")
            fatal_hits = scan_logs_for_fatal_errors(combined_logs)
            report["checks"].append({"name": "fatal_runtime_log_scan", "ok": not fatal_hits, "findings": fatal_hits})
            if fatal_hits:
                report["errors"].append(f"fatal runtime/native-library errors in container logs: {fatal_hits}")
        finally:
            _run(["docker", "rm", "-f", cname], timeout=30)

    if args.solution:
        sol_rep = validate_solution_yaml(
            Path(args.solution),
            allow_no_create_task=args.allow_no_create_task,
            sanitize_in_place=args.sanitize_solution,
            spec_path=Path(args.spec) if args.spec else None,
        )
        report["checks"].append({"name": "solution_yaml", "ok": sol_rep["status"] == "PASS", "detail": sol_rep})
        if sol_rep["status"] != "PASS":
            report["errors"].extend(sol_rep["errors"])

    if report["errors"]:
        report["status"] = "FAIL"
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    # solution subcommand
    p_sol = sub.add_parser("solution", help="Validate/sanitize solution.yaml")
    p_sol.add_argument("--config", required=True, type=Path)
    p_sol.add_argument("--spec", type=Path, default=None)
    p_sol.add_argument("--allow-no-create-task", action="store_true")
    p_sol.add_argument("--sanitize-in-place", action="store_true")
    p_sol.add_argument("--codex-log", type=Path, default=None, help="Optional codex.jsonl compliance scan")
    p_sol.add_argument("--report", type=Path, default=None)

    # docker subcommand
    p_doc = sub.add_parser("docker", help="Secret scan + offline/GPU runtime gate for a Docker image")
    p_doc.add_argument("--image", required=True)
    p_doc.add_argument("--max-size-gb", type=float, default=15.0)
    p_doc.add_argument("--expected-platform", default="linux/amd64")
    p_doc.add_argument("--require-start-sh", action="store_true")
    p_doc.add_argument("--workdir", default=None)
    p_doc.add_argument("--start-cmd", default=None, help="Override container startup shell command (e.g. './start.sh')")
    p_doc.add_argument("--gpu", default="none", help="Docker --gpus argument (e.g. 'device=0', 'all', or 'none')")
    p_doc.add_argument("--memory", default=None)
    p_doc.add_argument("--host-memory-gb", type=float, default=None, help="Total host memory in GB for multi-instance per-container ceiling calculation")
    p_doc.add_argument("--concurrent-instances", type=int, default=None, help="Number of concurrent container instances sharing the host")
    p_doc.add_argument("--host-overhead-gb", type=float, default=None, help="Reserved OS/evaluator overhead in GB (default: 3.0 when concurrent-instances > 1, else 0.0)")
    p_doc.add_argument("--cpus", default=None)
    p_doc.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars for runtime check")
    p_doc.add_argument(
        "--network-mode",
        choices=["offline", "hybrid"],
        default="offline",
        help="Container network mode for runtime check: 'offline' (--network=none, default) or 'hybrid' (bridge network for API-allowed competitions; secret leak scan remains enforced)",
    )
    p_doc.add_argument("--poison-external-env", action="store_true", help="Point MODEL_BASE_URL/OPENAI_BASE_URL to unreachable loopback to verify offline self-containment")
    p_doc.add_argument("--require-bin", action="append", default=["curl"], help="Required binary inside container (repeatable)")
    p_doc.add_argument("--ready-url", default="http://127.0.0.1:80/ready", help="Readiness URL probed inside container (empty to skip)")
    p_doc.add_argument("--ready-timeout", type=float, default=90.0)
    p_doc.add_argument("--smoke-cmd", default=None, help="Generic shell command run inside container after ready")
    p_doc.add_argument("--require-smoke", action="store_true", help="Fail gate if --smoke-cmd is omitted (prevents /ready-only passes)")
    p_doc.add_argument("--progress-contract-url", default=None, help="Optional streaming/progress endpoint URL inside container to verify intermediate evaluation fields after --smoke-cmd")
    p_doc.add_argument("--contract-json-file", default=None, help="Optional JSON file path inside container written by --smoke-cmd containing streaming/progress contract response")
    p_doc.add_argument("--require-progress-fields", default=None, help="Comma-separated required non-empty intermediate evaluation fields/dot-paths (e.g. 'status,asr_text,translation_text')")
    p_doc.add_argument("--require-direct-submit-gate", action="store_true", help="Fail gate unless --require-progress-fields is configured and passes (mandatory before skipping solution test)")
    p_doc.add_argument("--smoke-timeout", type=float, default=120.0)
    p_doc.add_argument("--max-smoke-latency", type=float, default=None)
    p_doc.add_argument("--skip-runtime", action="store_true", help="Run static/secret/size/platform checks only")
    p_doc.add_argument("--skip-source-scan", action="store_true", help="Skip in-image WORKDIR source compliance scan")
    p_doc.add_argument("--allow-precomputed", action="store_true", help="Allow precomputed/ lookup directories during source compliance scan")
    p_doc.add_argument("--continue-on-static-fail", action="store_true")
    p_doc.add_argument("--solution", type=Path, default=None)
    p_doc.add_argument("--spec", type=Path, default=None)
    p_doc.add_argument("--allow-no-create-task", action="store_true")
    p_doc.add_argument("--sanitize-solution", action="store_true")
    p_doc.add_argument("--codex-log", type=Path, default=None, help="Optional codex.jsonl compliance scan")
    p_doc.add_argument("--report", type=Path, default=None)

    # git subcommand
    p_git = sub.add_parser("git", help="Static Dockerfile COPY/ADD, YAML budget, and solution.yaml gate for git-commit delivery")
    p_git.add_argument("--repo", required=True, type=Path)
    p_git.add_argument("--ref", default="HEAD")
    p_git.add_argument("--build-context", default=".")
    p_git.add_argument("--dockerfile", action="append", default=[], help="Relative Dockerfile path inside repo (repeatable; defaults to all Dockerfile*)")
    p_git.add_argument("--yaml-enabled-check", action="append", default=[], help="Generic budget rule FILE:KEY_PATH:MAX[:ALLOW_CSV]")
    p_git.add_argument("--max-file-mb", type=float, default=50.0, help="Fail if committed file exceeds this size in MB (0 to disable)")
    p_git.add_argument("--values", type=Path, default=None, help="Optional values.yaml to verify PHANTHYMOTUS_REPO, PHANTHYMOTUS_COMMIT_ID, and conditional JP_VERSION")
    p_git.add_argument("--verify-remote-commit", action="store_true", help="Verify target git commit is pushed & reachable on remote (prevents Jetson 'reference is not a tree' failures)")
    p_git.add_argument("--remote", default=None, help="Git remote name or URL for --verify-remote-commit (defaults to values.yaml PHANTHYMOTUS_REPO or 'origin')")
    p_git.add_argument("--smoke-cmd", default=None, help="Optional local smoke command run inside --repo before git-based submission")
    p_git.add_argument("--smoke-timeout", type=float, default=120.0, help="Timeout in seconds for --smoke-cmd in git mode")
    p_git.add_argument("--require-jp-version", action="store_true", help="Enforce JP_VERSION ('5' or '6') in values.yaml even when absent from --spec required_env and values.yaml")
    p_git.add_argument("--host-memory-gb", type=float, default=None, help="Total host memory in GB for multi-instance per-container ceiling calculation")
    p_git.add_argument("--concurrent-instances", type=int, default=None, help="Number of concurrent instances sharing the host")
    p_git.add_argument("--host-overhead-gb", type=float, default=None, help="Reserved OS/evaluator overhead in GB (default: 3.0 when concurrent-instances > 1, else 0.0)")
    p_git.add_argument("--max-per-instance-mb", type=int, default=None, help="Explicit hard per-instance memory ceiling in MB (stricter of this and computed host ceiling applies)")
    p_git.add_argument("--estimated-instance-mb", type=float, default=None, help="Measured or estimated peak per-instance RSS in MB to enforce against the ceiling")
    p_git.add_argument("--solution", type=Path, default=None)
    p_git.add_argument("--spec", type=Path, default=None)
    p_git.add_argument("--model-dir", action="append", type=Path, default=[], help="Optional local model directory to scan against --spec hard_constraints.model_size_limits_mb")
    p_git.add_argument("--allow-no-create-task", action="store_true")
    p_git.add_argument("--sanitize-solution", action="store_true")
    p_git.add_argument("--codex-log", type=Path, default=None, help="Optional codex.jsonl compliance scan")
    p_git.add_argument("--report", type=Path, default=None)

    # codex-log subcommand
    p_cl = sub.add_parser("codex-log", help="Scan codex.jsonl for forbidden judge-flow / evaluationImage operations")
    p_cl.add_argument("--codex-log", dest="codex_log", type=Path, default=None, help="Path to codex.jsonl")
    p_cl.add_argument("codex_log_pos", nargs="?", type=Path, default=None, help="Path to codex.jsonl")
    p_cl.add_argument("--report", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.mode == "solution":
        report = validate_solution_yaml(
            args.config,
            allow_no_create_task=args.allow_no_create_task,
            sanitize_in_place=args.sanitize_in_place,
            spec_path=args.spec,
        )
        _apply_codex_log_check(report, getattr(args, "codex_log", None))

        if report["errors"]:
            report["status"] = "FAIL"
    elif args.mode == "docker":
        report = run_docker_gate(args)
    elif args.mode == "git":
        report = run_git_gate(args)
    elif args.mode == "codex-log":
        target_log = args.codex_log or args.codex_log_pos
        if target_log is None:
            ap.error("codex-log requires --codex-log <path>")
        report = validate_codex_log(target_log)
    else:  # pragma: no cover
        raise SystemExit(2)

    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
