"""Credential and URL handling shared by the live Strata benchmarks."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from urllib.parse import SplitResult, urlsplit

_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_LOOPBACK_AUTHORITY = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?", re.IGNORECASE)
_LOCAL_KEY_NAMES = ("STRATA_API_KEY", "API_KEY", "OPENAI_API_KEY")


def validate_base_url(url: str) -> SplitResult:
    if any(ord(c) < 33 or ord(c) == 127 or c == "\\" for c in url):
        raise ValueError("invalid benchmark base URL")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise ValueError("invalid benchmark base URL") from exc
    if not parts.hostname or parts.scheme not in {"http", "https"} or port == 0:
        raise ValueError("benchmark base URL must use HTTP or HTTPS and include a host")
    if parts.username is not None or parts.password is not None:
        raise ValueError("benchmark base URL must not contain credentials")
    if "?" in url or "#" in url:
        raise ValueError("benchmark base URL must not contain a query or fragment")
    if parts.hostname in _LOOPBACK and not _LOOPBACK_AUTHORITY.fullmatch(parts.netloc):
        raise ValueError("invalid loopback benchmark authority")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK:
        raise ValueError("benchmark base URL must use HTTPS for non-loopback hosts")
    return parts


def load_api_key(base_url: str, env_file: str | None, key_var: str | None) -> str:
    endpoint = validate_base_url(base_url)
    names = (key_var,) if key_var is not None else (
        _LOCAL_KEY_NAMES if endpoint.hostname in _LOOPBACK else ()
    )
    if not names:
        return ""
    values = {}
    if env_file is not None:
        for line in Path(env_file).read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() in names:
                values[name.strip()] = value.strip().strip('"').strip("'")
    for source in (values, os.environ):
        for name in names:
            if key := source.get(name):
                return key
    if key_var is not None:
        raise ValueError("the explicitly selected benchmark API key variable is empty or missing")
    return ""


def add_endpoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="loopback host for HTTP")
    parser.add_argument("--port", type=int, default=18086)
    parser.add_argument("--base-url", help="explicit base URL (HTTPS required for remote hosts)")
    parser.add_argument("--api-key-env", help="optional path to a file containing API key variables")
    parser.add_argument("--api-key-var", help="name of the API key variable to use for this endpoint")


def benchmark_endpoint(args: argparse.Namespace) -> tuple[str, str]:
    host = args.host
    if host == "::1":
        host = "[::1]"
    base = args.base_url if args.base_url is not None else f"http://{host}:{args.port}"
    return base.rstrip("/"), load_api_key(base, args.api_key_env, args.api_key_var)
