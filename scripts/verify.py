#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Deterministic repo checks and fixture-backed flows for Sparksi.

Commands:
  ./verify seed                 prepare fixtures, a local venv, and pinned tools
  ./verify run <flow>           exercise one named flow and report pass/fail
  ./verify screenshot <page>    save a PNG under verify-output/screenshots/
  ./verify check                run every rule; exit non-zero if any rule fails

No live cluster, GPU, or SSH is used. Node commands go to stub binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "verify-output"
VENV = ROOT / ".venv"
TOOLS = OUT / "tools"
HOME = OUT / "home"
BIN = OUT / "bin"
SHOTS = OUT / "screenshots"
DIST = OUT / "dist"
STAMP = OUT / "seed.stamp"

PYTHON_MIN = (3, 12)
RUFF_PIN = "ruff==0.17.7"
BUILD_PIN = "build==1.6.1"
GITLEAKS_VERSION = "8.30.1"
IMPECCABLE_VERSION = "0.1.17"

GITLEAKS_ASSETS = {
    ("Linux", "x86_64"): (
        "gitleaks_8.30.1_linux_x64.tar.gz",
        "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb",
    ),
    ("Linux", "aarch64"): (
        "gitleaks_8.30.1_linux_arm64.tar.gz",
        "e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080",
    ),
    ("Darwin", "x86_64"): (
        "gitleaks_8.30.1_darwin_x64.tar.gz",
        "dfe101a4db2255fc85120ac7f3d25e4342c3c20cf749f2c20a18081af1952709",
    ),
    ("Darwin", "arm64"): (
        "gitleaks_8.30.1_darwin_arm64.tar.gz",
        "b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5",
    ),
}
IMPECCABLE_LINUX_X64 = (
    "https://github.com/pbakaus/impeccable/releases/download/engine-v0.1.17/impeccable-linux-x64",
    "44c0d601e985980a9c39718fee15b48a8f7cbe67779f6ae05efe9124817ab629",
)

FLOWS = (
    "version",
    "config",
    "install-unit",
    "inventory",
    "serve",
    "refuse-load",
)
PAGES = {
    "overview": "/",
    "models": "/models",
    "library": "/library",
    "archive": "/archive",
    "network": "/network",
    "options": "/options",
    "tokens": "/tokens",
    "activity": "/activity",
    "cli-help": None,
}

BRAND_OK = {
    "peelsa": {"peelsa"},
    "sparksi": {"sparksi"},
    "xanthsi": {"xanthsi"},
}
BRAND_RE = re.compile(r"\b(peelsa|pelsa|peelsaa|peasa|peelza|sparksi|sparksy|sparksii|xanthsi|xanthi|xanthsy)\b", re.I)
BRAND_SKIP = {
    "verify",
    "scripts/verify.py",
    "tests/test_verify.py",
}
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".html", ".css", ".js",
    ".json", ".webmanifest", ".svg", ".example",
}

USAGE = """\
usage: ./verify <command> [args]
       ./verify --help

Commands:
  seed                 prepare deterministic fixtures, a local .venv, and pinned tools
  run <flow>           exercise a named flow: {flows}
  screenshot <page>    render a dashboard page or CLI output to verify-output/screenshots/<page>.png
                       pages: {pages}
  check                run every rule and exit non-zero if any rule is broken

Same inputs give the same result. Flows use fixture config and stub ssh/docker/nvidia-smi.
The dashboard is the UI; screenshot renders those pages, or CLI help for cli-help.
""".format(flows=", ".join(FLOWS), pages=", ".join(PAGES))


def venv_python() -> Path:
    return VENV / "bin" / "python"


def venv_bin(name: str) -> Path:
    return VENV / "bin" / name


def die(message: str, code: int = 2) -> int:
    print(message, file=sys.stderr)
    return code


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == expected:
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"download {url}")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:  # noqa: S310 - pinned GitHub release URLs
        shutil.copyfileobj(resp, out)
    got = sha256_file(tmp)
    if got != expected:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"hash mismatch for {dest.name}: {got} != {expected}")
    tmp.replace(dest)


def machine() -> tuple[str, str]:
    system = platform.system()
    arch = platform.machine().lower()
    if arch in {"amd64", "x64"}:
        arch = "x86_64"
    if arch in {"arm64", "aarch64"}:
        arch = "arm64" if system == "Darwin" else "aarch64"
    return system, arch


def write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def seed_stamp_value() -> str:
    req = (ROOT / ".github" / "requirements-ci.txt").read_bytes()
    extra = (ROOT / "scripts" / "verify-requirements.txt").read_bytes()
    payload = b"\n".join([
        req,
        extra,
        RUFF_PIN.encode(),
        BUILD_PIN.encode(),
        GITLEAKS_VERSION.encode(),
        IMPECCABLE_VERSION.encode(),
        sys.version.encode(),
    ])
    return hashlib.sha256(payload).hexdigest()


def ensure_python() -> None:
    if sys.version_info < PYTHON_MIN:
        raise SystemExit(f"Python {PYTHON_MIN[0]}.{PYTHON_MIN[1]}+ is required, found {sys.version.split()[0]}")


def seed(force_install: bool = False) -> int:
    ensure_python()
    for path in (OUT, TOOLS, HOME, BIN, SHOTS, DIST, HOME / ".config" / "sparksi", HOME / ".local" / "state", HOME / "run"):
        path.mkdir(parents=True, exist_ok=True)

    config_dir = HOME / ".config" / "sparksi"
    shutil.copyfile(ROOT / "config" / "sparksi.example.toml", config_dir / "sparksi.toml")
    shutil.copyfile(ROOT / "config" / "catalog.example.yaml", config_dir / "catalog.yaml")
    shutil.copyfile(ROOT / "config" / "sparksi.example.toml", OUT / "sparksi.example.toml")
    shutil.copyfile(ROOT / "config" / "catalog.example.yaml", OUT / "catalog.example.yaml")

    write_executable(BIN / "ssh", "#!/bin/sh\necho 'verify: ssh is stubbed' >&2\nexit 255\n")
    write_executable(BIN / "docker", "#!/bin/sh\necho 'verify: docker is stubbed' >&2\nexit 127\n")
    write_executable(BIN / "nvidia-smi", "#!/bin/sh\necho 'verify: nvidia-smi is stubbed' >&2\nexit 127\n")

    stamp = seed_stamp_value()
    need_install = force_install or not venv_python().is_file() or not STAMP.is_file() or STAMP.read_text(encoding="utf-8").strip() != stamp
    if need_install:
        if not venv_python().is_file():
            if VENV.exists():
                shutil.rmtree(VENV)
            subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        py = str(venv_python())
        subprocess.run(
            [py, "-m", "pip", "install", "-q", "--require-hashes", "-r", str(ROOT / ".github" / "requirements-ci.txt")],
            check=True,
        )
        subprocess.run(
            [py, "-m", "pip", "install", "-q", "--require-hashes", "-r", str(ROOT / "scripts" / "verify-requirements.txt")],
            check=True,
        )
        subprocess.run([py, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation", "-e", str(ROOT)], check=True)
        STAMP.write_text(stamp + "\n", encoding="utf-8")

    system, arch = machine()
    asset = GITLEAKS_ASSETS.get((system, arch))
    if asset is None:
        raise SystemExit(f"no pinned gitleaks build for {system} {arch}")
    archive_name, archive_hash = asset
    archive = TOOLS / archive_name
    download(
        f"https://github.com/gitleaks/gitleaks/releases/download/v{GITLEAKS_VERSION}/{archive_name}",
        archive,
        archive_hash,
    )
    gitleaks = TOOLS / "gitleaks"
    if not gitleaks.is_file():
        with tarfile.open(archive, "r:gz") as tar:
            member = next(m for m in tar.getmembers() if Path(m.name).name == "gitleaks")
            extracted = tar.extractfile(member)
            if extracted is None:
                raise SystemExit("gitleaks archive is missing the binary")
            gitleaks.write_bytes(extracted.read())
        gitleaks.chmod(gitleaks.stat().st_mode | stat.S_IEXEC)

    impeccable = TOOLS / "impeccable"
    if system == "Linux" and arch == "x86_64":
        download(IMPECCABLE_LINUX_X64[0], impeccable, IMPECCABLE_LINUX_X64[1])
        impeccable.chmod(impeccable.stat().st_mode | stat.S_IEXEC)
    elif not impeccable.is_file() and not os.environ.get("IMPECCABLE_BIN"):
        print("impeccable: pinned binary is linux-x64; set IMPECCABLE_BIN on this platform", file=sys.stderr)

    print(f"seed: fixtures in {OUT.relative_to(ROOT)}")
    print(f"seed: python {venv_python()}")
    print("seed: ok")
    return 0


def ensure_seeded() -> None:
    if not STAMP.is_file() or not venv_python().is_file() or not (TOOLS / "gitleaks").is_file():
        rc = seed()
        if rc != 0:
            raise SystemExit(rc)
    if Path(sys.executable).resolve() != venv_python().resolve():
        os.execv(str(venv_python()), [str(venv_python()), str(ROOT / "scripts" / "verify.py"), *sys.argv[1:]])


def fixture_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(HOME)
    env["XDG_CONFIG_HOME"] = str(HOME / ".config")
    env["XDG_RUNTIME_DIR"] = str(HOME / "run")
    env["SPARKSI_CONFIG"] = str(HOME / ".config" / "sparksi" / "sparksi.toml")
    env["SPARKSI_CATALOG"] = str(HOME / ".config" / "sparksi" / "catalog.yaml")
    env["SPARKSI_STATE_DIR"] = str(HOME / "state")
    env["PATH"] = f"{BIN}{os.pathsep}{VENV / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["SPARKSI_PROTECT"] = "video-service"
    for key in ("SPARKSI_SERVER", "DGX_MEM_CONFIG", "DGX_MEM_CATALOG"):
        env.pop(key, None)
    (HOME / "state").mkdir(parents=True, exist_ok=True)
    return env


def run_cmd(cmd: list[str], **kw) -> subprocess.CompletedProcess[str]:
    kw.setdefault("text", True)
    kw.setdefault("capture_output", True)
    kw.setdefault("env", fixture_env())
    kw.setdefault("cwd", str(ROOT))
    return subprocess.run(cmd, check=False, **kw)


def sparksi_bin() -> str:
    path = venv_bin("sparksi")
    if not path.is_file():
        raise SystemExit("seed first: sparksi is not installed in .venv")
    return str(path)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_http(url: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 - loopback fixture server
                if int(resp.status) == 200:
                    return
                last = f"status {resp.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = str(exc)
        time.sleep(0.2)
    raise SystemExit(f"server did not answer {url}: {last}")


class FixtureServer:
    def __init__(self) -> None:
        self.port = free_port()
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "FixtureServer":
        cmd = [
            sparksi_bin(), "serve",
            "--port", str(self.port),
            "--bind", "127.0.0.1",
            "--no-announce",
            "--state-dir", str(HOME / "state"),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=fixture_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            wait_http(f"http://127.0.0.1:{self.port}/")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.communicate()
        self.proc = None

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"


def flow_version() -> tuple[bool, str]:
    proc = run_cmd([sparksi_bin(), "--version"])
    text = (proc.stdout + proc.stderr).strip()
    version = package_version()
    ok = proc.returncode == 0 and text == f"sparksi {version}"
    return ok, text or f"exit {proc.returncode}"


def flow_config() -> tuple[bool, str]:
    cfg = str(HOME / ".config" / "sparksi" / "sparksi.toml")
    validate = run_cmd([sparksi_bin(), "config", "validate", "--file", cfg])
    show = run_cmd([sparksi_bin(), "config", "show", "--file", cfg])
    ok = validate.returncode == 0 and show.returncode == 0
    detail = (validate.stdout + validate.stderr + show.stdout[:400]).strip()
    if ok:
        try:
            data = json.loads(show.stdout)
        except json.JSONDecodeError as exc:
            return False, f"config show was not JSON: {exc}"
        names = json.dumps(data)
        if "spark-a" not in names or "spark-b" not in names:
            return False, "config show did not name the fixture Sparks"
    return ok, detail


def flow_install_unit() -> tuple[bool, str]:
    proc = run_cmd([sparksi_bin(), "install-unit", "--print", "--unit", "controller"])
    text = proc.stdout
    exec_lines = [line for line in text.splitlines() if line.startswith("ExecStart=")]
    ok = (
        proc.returncode == 0
        and exec_lines
        and all("sparksi serve --port 7500" in line and "0.0.0.0" not in line for line in exec_lines)
    )
    return ok, text.strip() or proc.stderr.strip()


def flow_inventory() -> tuple[bool, str]:
    proc = run_cmd([sparksi_bin(), "inventory"], timeout=60)
    text = (proc.stdout + proc.stderr).strip()
    # Fixture Sparks are unreachable through the stub ssh; the command must still finish.
    ok = proc.returncode in (0, 1, 2) and text != ""
    return ok, text[:800]


def flow_serve() -> tuple[bool, str]:
    with FixtureServer() as server:
        lines = []
        for path in ("/", "/api/config", "/api/status", "/models"):
            with urllib.request.urlopen(server.url(path), timeout=15) as resp:  # noqa: S310
                body = resp.read()
                lines.append(f"GET {path} -> {resp.status} ({len(body)} bytes)")
                if int(resp.status) != 200:
                    return False, "\n".join(lines)
                if path == "/" and b"Sparksi" not in body:
                    return False, "dashboard HTML did not contain Sparksi"
        return True, "\n".join(lines)


def flow_refuse_load() -> tuple[bool, str]:
    proc = run_cmd([sparksi_bin(), "load"])
    text = (proc.stdout + proc.stderr).strip()
    ok = proc.returncode == 2 and text != ""
    return ok, text


FLOW_FUNCS = {
    "version": flow_version,
    "config": flow_config,
    "install-unit": flow_install_unit,
    "inventory": flow_inventory,
    "serve": flow_serve,
    "refuse-load": flow_refuse_load,
}


def cmd_run(flow: str) -> int:
    if flow not in FLOW_FUNCS:
        return die(f"unknown flow {flow!r}. choose one of: {', '.join(FLOWS)}")
    ensure_seeded()
    ok, detail = FLOW_FUNCS[flow]()
    print(detail)
    print(f"run {flow}: {'pass' if ok else 'fail'}")
    return 0 if ok else 1


def chrome_bin() -> str | None:
    # Prefer the real binary. Some environments wrap google-chrome and keep it
    # attached to a debugging session, which never exits after --screenshot.
    for candidate in (
        "/opt/google/chrome/chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if Path(candidate).is_file():
            return candidate
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


def chrome_screenshot(url: str, dest: Path) -> None:
    binary = chrome_bin()
    if binary is None:
        raise SystemExit("screenshot needs Chrome or Chromium on PATH")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    profile = Path(tempfile.mkdtemp(prefix="sparksi-chrome-", dir=str(OUT)))
    cmd = [
        binary,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--disable-background-networking",
        "--no-first-run",
        "--no-default-browser-check",
        "--hide-scrollbars",
        "--window-size=1280,900",
        f"--user-data-dir={profile}",
        f"--screenshot={dest}",
        url,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 15)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            stdout, stderr = proc.communicate()
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    if not dest.is_file() or dest.stat().st_size < 100:
        raise SystemExit(
            f"screenshot failed ({proc.returncode}): {(stderr or stdout or '')[-500:]}"
        )


def render_cli_help(dest: Path) -> None:
    proc = run_cmd([sparksi_bin(), "--help"])
    text = proc.stdout or proc.stderr
    html = OUT / "cli-help.html"
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    html.write_text(
        "<!doctype html><meta charset='utf-8'><title>sparksi --help</title>"
        "<body style='margin:24px;background:#08090a;color:#f7f8f8;font:14px/1.4 ui-monospace,monospace'>"
        f"<pre>{escaped}</pre></body>",
        encoding="utf-8",
    )
    chrome_screenshot(html.resolve().as_uri(), dest)


def cmd_screenshot(page: str) -> int:
    if page not in PAGES:
        return die(f"unknown page {page!r}. choose one of: {', '.join(PAGES)}")
    ensure_seeded()
    dest = SHOTS / f"{page}.png"
    if page == "cli-help":
        render_cli_help(dest)
        print("screenshot: rendered CLI help (no dashboard chrome on this page)")
    else:
        with FixtureServer() as server:
            chrome_screenshot(server.url(PAGES[page]), dest)
        print(f"screenshot: rendered dashboard page {page}")
    print(dest.relative_to(ROOT))
    return 0


def package_version() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def init_version() -> str:
    text = (ROOT / "src" / "sparksi" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    if not match:
        raise SystemExit("src/sparksi/__init__.py has no __version__")
    return match.group(1)


def git_tracked() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    return [p for p in proc.stdout.decode().split("\0") if p]


def git_visible() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "-co", "--exclude-standard"],
        check=True,
        capture_output=True,
    )
    return [p for p in proc.stdout.decode().split("\0") if p]


class Rule:
    def __init__(self, name: str) -> None:
        self.name = name
        self.ok = True
        self.lines: list[str] = []

    def fail(self, message: str) -> None:
        self.ok = False
        self.lines.append(message)

    def add(self, message: str) -> None:
        if message:
            self.lines.append(message.rstrip())


def run_rule(name: str, fn) -> Rule:
    rule = Rule(name)
    print(f"== {name} ==", flush=True)
    try:
        fn(rule)
    except subprocess.CalledProcessError as exc:
        rule.fail(f"command failed ({exc.returncode}): {exc.cmd}")
        if exc.stdout:
            rule.add(exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode())
        if exc.stderr:
            rule.add(exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode())
    except Exception as exc:  # noqa: BLE001 - a rule crash is a failed rule
        rule.fail(f"{type(exc).__name__}: {exc}")
    status = "pass" if rule.ok else "FAIL"
    if not rule.ok and not any(line.startswith("FAILED:") for line in rule.lines):
        saw = rule.lines[-1] if rule.lines else "rule failed"
        rule.lines.append(
            "\n".join([
                f"FAILED:    {rule.name}",
                "EXPECTED:  the rule passes",
                f"SAW:       {saw}",
                "FENCE:     tests, assertions, AGENTS.md",
                "DEAD ENDS: none recorded",
            ])
        )
    for line in rule.lines:
        print(line)
    print(f"{name}: {status}", flush=True)
    return rule


def rule_identity(rule: Rule) -> None:
    proc = subprocess.run(
        [str(venv_python()), str(ROOT / "scripts" / "check_identifiers.py"), str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("identity guard failed")


def rule_stdlib(rule: Rule) -> None:
    proc = subprocess.run(
        [str(venv_python()), str(ROOT / "scripts" / "check_stdlib.py"), str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("stdlib guard failed")


def rule_lint(rule: Rule) -> None:
    ruff = venv_bin("ruff")
    proc = subprocess.run(
        [str(ruff), "check", "src", "tests", "scripts"],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("ruff failed")
    version = subprocess.run([str(ruff), "--version"], check=False, capture_output=True, text=True)
    rule.add(version.stdout)
    if RUFF_PIN.split("==", 1)[1] not in version.stdout:
        rule.fail(f"ruff is not pinned to {RUFF_PIN}")


def rule_ruff_pin(rule: Rule) -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pin = next(r for r in data["project"]["optional-dependencies"]["dev"] if str(r).startswith("ruff"))
    rule.add(f"pyproject: {pin}")
    req = (ROOT / ".github" / "requirements-ci.txt").read_text(encoding="utf-8")
    if pin != RUFF_PIN:
        rule.fail(f"dev extra pin {pin} != {RUFF_PIN}")
    if f"{pin} \\" not in req and f"{pin}\n" not in req:
        rule.fail("CI requirements ruff pin does not match pyproject")


def rule_ui_colors(rule: Rule) -> None:
    proc = subprocess.run(
        [str(venv_python()), str(ROOT / "scripts" / "check_ui_colors.py")],
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("ui colors failed")


def rule_design(rule: Rule) -> None:
    binary = os.environ.get("IMPECCABLE_BIN") or str(TOOLS / "impeccable")
    if not Path(binary).is_file():
        rule.fail(f"impeccable binary missing: {binary}")
        return
    env = os.environ.copy()
    env["IMPECCABLE_BIN"] = binary
    proc = subprocess.run(
        [str(venv_python()), str(ROOT / "scripts" / "check_design.py"), str(ROOT / "src" / "sparksi" / "static" / "index.html")],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("design detect failed")


def rule_secrets(rule: Rule) -> None:
    gitleaks = TOOLS / "gitleaks"
    git_scan = subprocess.run(
        [str(gitleaks), "detect", "--source", str(ROOT), "--redact", "--verbose"],
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(git_scan.stdout + git_scan.stderr)
    if git_scan.returncode != 0:
        rule.fail("gitleaks found secrets in git history or failed")
    with tempfile.TemporaryDirectory(prefix="sparksi-gitleaks-") as tmp_s:
        tmp = Path(tmp_s)
        for rel in git_visible():
            src = ROOT / rel
            if not src.is_file():
                continue
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        tree_scan = subprocess.run(
            [
                str(gitleaks), "detect", "--no-git", "--source", str(tmp),
                "--redact", "--verbose",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    rule.add(tree_scan.stdout + tree_scan.stderr)
    if tree_scan.returncode != 0:
        rule.fail("gitleaks found secrets in the working tree or failed")


def rule_forbidden_files(rule: Rule) -> None:
    bad = []
    for rel in git_tracked():
        name = Path(rel).name
        if name in {"sparksi.toml", "catalog.yaml", "unlock.token"} or ".bak" in name:
            bad.append(rel)
    if bad:
        rule.fail("forbidden files are tracked: " + ", ".join(bad))
    else:
        rule.add("forbidden files: none tracked")


def rule_tests(rule: Rule) -> None:
    proc = subprocess.run(
        [str(venv_python()), "-m", "pytest"],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
    rule.add(tail)
    if proc.returncode != 0:
        rule.fail("pytest failed")


def rule_package_build(rule: Rule) -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)
    proc = subprocess.run(
        [str(venv_python()), "-m", "build", "--outdir", str(DIST)],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("local sdist/wheel build failed")
        return
    wheels = list(DIST.glob("sparksi-*.whl"))
    sdists = list(DIST.glob("sparksi-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        rule.fail(f"expected one wheel and one sdist, found {wheels} {sdists}")
        return
    version = package_version()
    if version not in wheels[0].name or version not in sdists[0].name:
        rule.fail("built artifacts do not carry the package version")
    names = set(zipfile.ZipFile(wheels[0]).namelist())
    for required in (
        "sparksi/examples/catalog.example.yaml",
        "sparksi/examples/sparksi.example.toml",
        "sparksi/static/index.html",
    ):
        if required not in names:
            rule.fail(f"wheel missing {required}")
    rule.add(f"built {wheels[0].name} and {sdists[0].name} (local only, not uploaded)")


def rule_wheel_first_run(rule: Rule) -> None:
    proc = subprocess.run(
        [str(venv_python()), str(ROOT / "scripts" / "check_wheel.py")],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    rule.add(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        rule.fail("wheel first-run path failed")


def rule_version(rule: Rule) -> None:
    version = package_version()
    init = init_version()
    rule.add(f"pyproject: {version}")
    rule.add(f"sparksi.__version__: {init}")
    if version != init:
        rule.fail("pyproject.toml version does not match sparksi.__version__")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## {re.escape(version)}\b", changelog, re.M):
        rule.fail(f"CHANGELOG.md has no ## {version} section")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if version not in readme:
        rule.fail(f"README.md does not mention version {version}")
    proc = run_cmd([sparksi_bin(), "--version"])
    printed = (proc.stdout + proc.stderr).strip()
    rule.add(printed)
    if printed != f"sparksi {version}":
        rule.fail("CLI --version does not match package metadata")


def rule_brand(rule: Rule) -> None:
    hits: list[str] = []
    for rel in git_tracked():
        if rel in BRAND_SKIP:
            continue
        path = ROOT / rel
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"NOTICE", "LICENSE"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for match in BRAND_RE.finditer(text):
            word = match.group(1)
            key = word.lower()
            family = "peelsa" if "peel" in key or key == "pelsa" or key == "peasa" else (
                "sparksi" if key.startswith("sparks") else "xanthsi"
            )
            allowed = BRAND_OK[family]
            if key not in allowed:
                hits.append(f"{rel}: misspelled brand {word!r}")
            elif word not in {key, key.capitalize(), key.upper()} and word != "Peelsa" and family == "peelsa":
                # Keep Peelsa / peelsa / PEELSA. Flag mixed forms such as PeelSa.
                if word not in {"Peelsa", "peelsa", "PEELSA"}:
                    hits.append(f"{rel}: inconsistent brand spelling {word!r}")
    if hits:
        for hit in hits:
            rule.fail(hit)
    else:
        rule.add("brand spelling: Peelsa, Sparksi, Xanthsi")


def rule_examples(rule: Rule) -> None:
    for name in ("catalog.example.yaml", "sparksi.example.toml"):
        packaged = ROOT / "src" / "sparksi" / "examples" / name
        source = ROOT / "config" / name
        if packaged.read_bytes() != source.read_bytes():
            rule.fail(f"copy config/{name} to src/sparksi/examples/{name}")
        else:
            rule.add(f"{name}: packaged copy matches config/")


HARNESS_FILES = (
    "AGENTS.md",
    "HANDOFF.md",
    "team/lessons.md",
    "verify",
    ".agents/agents/verifier.md",
    ".agents/agents/scribe.md",
    ".agents/hooks.json",
    ".agents/hooks/stop-verify.sh",
)
HARNESS_SECTIONS = ("Proof commands", "Done means", "Ownership", "Never")
SENSITIVE_PATHS = (
    "verify",
    "AGENTS.md",
    ".agents/**",
    ".cursor/**",
    ".github/workflows/**",
    "pyproject.toml",
)
ALLOWED_OWNERS = {"Engineering", "Peelsa", "Inference", "Checker"}
APPROVAL_SENTENCE = "John decides. Nothing ships, merges, files, or gets paid for without his explicit OK."
SECRETS_SENTENCE = "Never commit passwords, API keys, tokens, account numbers, SSNs, EINs, or John's home address. Say where a secret lives, never what it is."
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def fail_block(rule: Rule, expected: str, saw: str, fence: str = "tests, assertions, AGENTS.md") -> None:
    rule.fail(
        "\n".join([
            f"FAILED:    {rule.name}",
            f"EXPECTED:  {expected}",
            f"SAW:       {saw}",
            f"FENCE:     {fence}",
            "DEAD ENDS: none recorded",
        ])
    )


def normalize_rule_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[`*_#\[\]()|>~-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def agents_units(text: str) -> list[str]:
    units: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#") or line.startswith("|") or line.startswith("```") or not line:
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        line = re.sub(r"^\d+\.\s+", "", line)
        units.append(line)
        units.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip())
    return units


def path_matches(pattern: str, files: list[str]) -> bool:
    from pathlib import PurePosixPath

    pat = pattern.strip("`")
    for rel in files:
        path = PurePosixPath(rel)
        if path.match(pat) or rel == pat:
            return True
        if pat.endswith("/**") and (rel == pat[:-3] or rel.startswith(pat[:-2])):
            return True
    return False


def rule_harness_files(rule: Rule) -> None:
    missing = [rel for rel in HARNESS_FILES if not (ROOT / rel).is_file()]
    skills = ROOT / ".agents" / "skills"
    rules = ROOT / ".cursor" / "rules"
    if not skills.is_dir():
        missing.append(".agents/skills/")
    elif not any(skills.iterdir()):
        missing.append(".agents/skills/.gitkeep")
    if not rules.is_dir():
        missing.append(".cursor/rules/")
    if missing:
        fail_block(rule, "every harness file from the standard exists", "missing: " + ", ".join(missing))
    else:
        rule.add("harness files present")


def rule_agents_md_length(rule: Rule) -> None:
    lines = (ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()
    rule.add(f"AGENTS.md lines: {len(lines)}")
    if len(lines) > 110:
        fail_block(rule, "AGENTS.md is at most 110 lines", f"{len(lines)} lines")


def rule_agents_md_sections(rule: Rule) -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (.+)$", text, re.M)
    if heads != list(HARNESS_SECTIONS):
        fail_block(rule, "exactly Proof commands, Done means, Ownership, Never", f"found {heads}")
        return
    if DATE_RE.search(text):
        fail_block(rule, "AGENTS.md contains no dates", DATE_RE.search(text).group(0))
        return
    if APPROVAL_SENTENCE not in text:
        fail_block(rule, "AGENTS.md contains the required approval sentence word for word", "sentence missing")
        return
    if SECRETS_SENTENCE not in text:
        fail_block(rule, "AGENTS.md contains the full secrets sentence word for word", "sentence missing")
        return
    rule.add("AGENTS.md sections ok")


def rule_proof_commands(rule: Rule) -> None:
    verify = ROOT / "verify"
    if not verify.is_file() or not os.access(verify, os.X_OK):
        fail_block(rule, "./verify is executable", "verify missing or not executable")
        return
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    match = re.search(r"## Proof commands\s+```bash\n(.*?)```", text, re.S)
    if not match:
        fail_block(rule, "Proof commands has a bash block", "block missing")
        return
    commands = []
    for raw in match.group(1).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        commands.append(line)
    if not commands or commands[0] != "./verify check":
        fail_block(rule, "./verify check is the first proof command", str(commands))
        return
    for cmd in commands:
        if cmd == "./verify check":
            rule.add("skip ./verify check to avoid recursion")
            continue
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            fail_block(rule, f"{cmd} exits 0", f"exit {proc.returncode}: {(proc.stdout + proc.stderr)[-300:]}")
            return
        rule.add(f"{cmd}: exit 0")


def rule_ownership(rule: Rule) -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| Path |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            if re.match(r"\| ---", line):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 3:
                rows.append((cells[0].strip("`"), cells[1], cells[2]))
    if not rows:
        fail_block(rule, "Ownership table has rows", "no rows")
        return
    files = git_visible()
    seen: dict[str, str] = {}
    listed = {path for path, _, _ in rows}
    for path, owner, signoff in rows:
        if path in seen:
            fail_block(rule, "each ownership path has one owner", f"duplicate {path}")
            return
        seen[path] = owner
        if owner not in ALLOWED_OWNERS and not owner.startswith("UNRESOLVED (was:"):
            fail_block(rule, "owner is Engineering, Peelsa, Inference, Checker, or UNRESOLVED", f"{path}: {owner}")
            return
        if owner.startswith("UNRESOLVED"):
            rule.add(f"warning: unresolved owner for {path}: {owner}")
        if not path_matches(path, files):
            fail_block(rule, f"{path} matches at least one repo file", "no match", fence="Ownership table")
            return
        if path in SENSITIVE_PATHS and "Checker" not in signoff:
            fail_block(rule, f"{path} has Checker sign-off", f"sign-off {signoff!r}")
            return
    for sensitive in SENSITIVE_PATHS:
        if sensitive not in listed:
            fail_block(rule, f"sensitive path {sensitive} is listed", "missing from Ownership")
            return
    rule.add(f"ownership rows: {len(rows)}")


def parse_frontmatter(text: str) -> dict[str, str] | None:
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end < 0:
        return None
    data: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip("\"'")
    return data


def rule_mdc_frontmatter(rule: Rule) -> None:
    folder = ROOT / ".cursor" / "rules"
    files = sorted(folder.glob("*.mdc")) if folder.is_dir() else []
    for path in files:
        data = parse_frontmatter(path.read_text(encoding="utf-8"))
        if data is None:
            fail_block(rule, f"{path.name} has YAML frontmatter", "missing or unreadable")
            return
        if data.get("alwaysApply", "").lower() == "true":
            fail_block(rule, "alwaysApply is not true", f"{path.name} sets alwaysApply true")
            return
        if not data.get("globs") and not data.get("description"):
            fail_block(rule, "globs or description is non-empty", f"{path.name} has neither")
            return
    rule.add(f"mdc files: {len(files)}")


def rule_no_md_in_cursor_rules(rule: Rule) -> None:
    folder = ROOT / ".cursor" / "rules"
    bad = sorted(p.name for p in folder.glob("*.md")) if folder.is_dir() else []
    if bad:
        fail_block(rule, "no .md files in .cursor/rules", ", ".join(bad))
    else:
        rule.add("no md in .cursor/rules")


def rule_no_duplicate_rules(rule: Rule) -> None:
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    needles = []
    for unit in agents_units(agents):
        norm = normalize_rule_text(unit)
        if len(norm.split()) >= 6:
            needles.append(norm)
    haystacks: list[tuple[str, str]] = []
    for folder in (ROOT / ".cursor" / "rules", ROOT / ".agents"):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".mdc", ".json", ".sh"}:
                haystacks.append((str(path.relative_to(ROOT)), normalize_rule_text(path.read_text(encoding="utf-8"))))
    for needle in needles:
        for rel, hay in haystacks:
            if needle in hay:
                fail_block(rule, "engine folders do not copy AGENTS.md sentences", f"{rel} copies: {needle}")
                return
    rule.add("no duplicated harness sentences")


def rule_handoff_sections(rule: Rule) -> None:
    text = (ROOT / "HANDOFF.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (.+)$", text, re.M)
    if heads != ["Goal", "Done", "Tried", "Next", "Never"]:
        fail_block(rule, "HANDOFF.md has Goal, Done, Tried, Next, Never", f"found {heads}")
    else:
        rule.add("HANDOFF.md sections ok")


def rule_lessons_format(rule: Rule) -> None:
    lines = (ROOT / "team" / "lessons.md").read_text(encoding="utf-8").splitlines()
    heads = [line for line in lines if line.startswith("#")]
    if len(heads) != 1:
        fail_block(rule, "team/lessons.md has one heading", f"headings {heads}")
        return
    if any(DATE_RE.search(line) for line in lines[:5]):
        fail_block(rule, "no dates in the first 5 lines of team/lessons.md", "date found")
        return
    body = [line for line in lines[1:] if line.strip()]
    if any(not line.startswith("- ") for line in body):
        fail_block(rule, "lessons body is bullets only", "non-bullet line found")
        return
    rule.add("lessons format ok")


def hook_command_script(command: str, base: Path) -> Path | None:
    parts = str(command).split()
    if not parts:
        return None
    script = (base / parts[0]).resolve()
    return script


def rule_hooks_json(rule: Rule) -> None:
    path = ROOT / ".agents" / "hooks.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail_block(rule, ".agents/hooks.json parses", str(exc))
        return
    if "hooks" not in data or not isinstance(data.get("hooks"), dict):
        fail_block(rule, ".agents/hooks.json has a top-level hooks object", "hooks object missing")
        return
    if "Stop" in data or "stop" in data:
        fail_block(rule, "Stop lives under hooks, not at the top level", "top-level Stop found")
        return
    stop = data["hooks"].get("Stop")
    if not stop:
        fail_block(rule, "hooks.json has a Stop entry", "Stop missing")
        return
    command = stop[0].get("command") if isinstance(stop, list) else stop.get("command")
    if "--engine agy" not in str(command):
        fail_block(rule, "AGY Stop command includes --engine agy", str(command))
        return
    script = hook_command_script(str(command), ROOT / ".agents")
    if script is None or not script.is_file() or not os.access(script, os.X_OK):
        fail_block(rule, "AGY Stop command resolves under .agents/ to an executable script", str(command))
        return
    body = script.read_text(encoding="utf-8")
    if "count" not in body or "-ge 3" not in body or "ATTEMPTS" not in body:
        fail_block(rule, "stop script caps attempts at 3 with count >= 3", "cap not found in script")
        return
    cursor_path = ROOT / ".cursor" / "hooks.json"
    if cursor_path.is_file():
        try:
            cursor = json.loads(cursor_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            fail_block(rule, ".cursor/hooks.json parses", str(exc))
            return
        cursor_stop = (cursor.get("hooks") or {}).get("stop")
        if not cursor_stop:
            fail_block(rule, ".cursor/hooks.json has a stop entry", "stop missing")
            return
        cursor_command = cursor_stop[0].get("command") if isinstance(cursor_stop, list) else cursor_stop.get("command")
        if "--engine cursor" not in str(cursor_command):
            fail_block(rule, "Cursor stop command includes --engine cursor", str(cursor_command))
            return
        cursor_script = hook_command_script(str(cursor_command), ROOT)
        if cursor_script is None or not cursor_script.is_file():
            fail_block(rule, "Cursor stop command resolves from the repo root", str(cursor_command))
            return
    selftest = subprocess.run(
        [str(script), "--selftest"],
        cwd=str(ROOT / ".agents"),
        check=False,
        capture_output=True,
        text=True,
    )
    if selftest.returncode != 0:
        fail_block(rule, "stop-verify.sh --selftest exits 0", selftest.stderr or selftest.stdout)
        return
    lines = [line for line in selftest.stdout.splitlines() if line.strip()]
    shapes = []
    for line in lines:
        try:
            shapes.append(json.loads(line))
        except json.JSONDecodeError:
            fail_block(rule, "selftest prints JSON shapes", line)
            return
    agy = next((item for item in shapes if item.get("decision") == "continue"), None)
    cursor_shape = next((item for item in shapes if "followup_message" in item), None)
    if agy is None or cursor_shape is None:
        fail_block(rule, "selftest prints the AGY and Cursor red shapes", selftest.stdout)
        return
    reason = str(agy.get("reason") or "")
    if "selftest-rule" not in reason:
        fail_block(rule, "selftest reason names the failing rule", reason)
        return
    if "PASS" in reason or ": pass" in reason:
        fail_block(rule, "selftest reason has no PASS lines", reason)
        return
    if reason.count("FENCE:") != 1 or reason.count("DEAD ENDS:") != 1:
        fail_block(rule, "selftest reason has one FENCE and one DEAD ENDS", reason)
        return
    if "FAILED:" not in reason or reason.count("FAILED:") != 1:
        fail_block(rule, "selftest reason is one flat failure block", reason)
        return
    rule.add("hooks.json ok")


def rule_agent_frontmatter(rule: Rule) -> None:
    folder = ROOT / ".agents" / "agents"
    if not folder.is_dir():
        fail_block(rule, ".agents/agents exists", "missing")
        return
    for path in sorted(folder.glob("*.md")):
        data = parse_frontmatter(path.read_text(encoding="utf-8")) or {}
        if "model" in data or "tools" in data:
            fail_block(rule, "agent frontmatter has no model or tools key", f"{path.name}: {sorted(data)}")
            return
    doc = ROOT / "docs" / "agents" / "agy.md"
    if not doc.is_file():
        fail_block(rule, "docs/agents/agy.md exists", "missing")
        return
    text = doc.read_text(encoding="utf-8")
    builder = "agy --model gemini-pro-orchestrator-neon --settings"
    verifier = "agy --agent verifier --model claude-sonnet-5-5-medium"
    if builder not in text or verifier not in text:
        fail_block(rule, "agy.md has both launch commands", "launch command missing")
        return
    rule.add("agent frontmatter ok")


RULES = (
    ("identity-guard", rule_identity),
    ("stdlib-guard", rule_stdlib),
    ("lint", rule_lint),
    ("ruff-pin", rule_ruff_pin),
    ("ui-colors", rule_ui_colors),
    ("design-detect", rule_design),
    ("secrets", rule_secrets),
    ("forbidden-files", rule_forbidden_files),
    ("tests", rule_tests),
    ("package-build", rule_package_build),
    ("wheel-first-run", rule_wheel_first_run),
    ("version", rule_version),
    ("brand", rule_brand),
    ("packaged-examples", rule_examples),
    ("harness-files", rule_harness_files),
    ("agents-md-length", rule_agents_md_length),
    ("agents-md-sections", rule_agents_md_sections),
    ("proof-commands-run", rule_proof_commands),
    ("ownership-paths-exist", rule_ownership),
    ("mdc-frontmatter", rule_mdc_frontmatter),
    ("no-md-in-cursor-rules", rule_no_md_in_cursor_rules),
    ("no-duplicate-rules", rule_no_duplicate_rules),
    ("handoff-sections", rule_handoff_sections),
    ("lessons-format", rule_lessons_format),
    ("hooks-json", rule_hooks_json),
    ("agent-frontmatter", rule_agent_frontmatter),
)


def cmd_check() -> int:
    ensure_seeded()
    results = [run_rule(name, fn) for name, fn in RULES]
    failed = [rule.name for rule in results if not rule.ok]
    print("== summary ==")
    for rule in results:
        print(f"{rule.name}: {'pass' if rule.ok else 'FAIL'}")
    if failed:
        print(f"check: {len(failed)} rule(s) failed: {', '.join(failed)}")
        return 1
    print("check: all rules passed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./verify", add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("seed", add_help=False)
    run = sub.add_parser("run", add_help=False)
    run.add_argument("flow", nargs="?")
    shot = sub.add_parser("screenshot", add_help=False)
    shot.add_argument("page", nargs="?")
    sub.add_parser("check", add_help=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help", "help"}:
        print(USAGE)
        return 0
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra:
        print(USAGE)
        return die(f"unexpected arguments: {' '.join(extra)}")
    if args.help or args.cmd is None:
        print(USAGE)
        return 0
    if args.cmd == "seed":
        return seed()
    if args.cmd == "run":
        if not args.flow:
            print("flows: " + ", ".join(FLOWS))
            return die("run needs a flow name")
        return cmd_run(args.flow)
    if args.cmd == "screenshot":
        if not args.page:
            print("pages: " + ", ".join(PAGES))
            return die("screenshot needs a page name")
        return cmd_screenshot(args.page)
    if args.cmd == "check":
        return cmd_check()
    print(USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
