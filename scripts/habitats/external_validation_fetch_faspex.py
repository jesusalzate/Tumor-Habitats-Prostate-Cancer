#!/usr/bin/env python3
"""Download a TCIA Faspex 5 public package (e.g. Prostate Fused-MRI-Pathology histology)
with IBM `ascp`, guarding the group disk quota.

The public link is exchanged for a bearer token (OAuth `authorize_public_link`), a
`connect` transfer spec is requested and `ascp` is run with resume enabled. Before the
transfer the Lustre group quota must have at least --min-free-gb free; during the
transfer the target directory is measured every minute and `ascp` is stopped if it
grows past --max-gb.

`ascp` is not bundled: extract it from IBM Aspera Connect for Linux and pass --ascp and
--key (connect/bin/ascp and connect/etc/asperaweb_id_dsa.openssh).
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

if Path("/etc/pki/tls/certs/ca-bundle.crt").is_file():
    os.environ.setdefault("SSL_CERT_FILE", "/etc/pki/tls/certs/ca-bundle.crt")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOST = "faspex.cancerimagingarchive.net"
CLIENT_ID = "ff9aa63a-72e1-436f-82ef-5677eb1f7aee"  # public web client id from /aspera/faspex/config.js
FUSED_PATHOLOGY_LINK = (
    "https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context="
    "eyJyZXNvdXJjZSI6InBhY2thZ2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6Ijc0NSIs"
    "InBhc3Njb2RlIjoiM2RmNWQwYjc5M2QzZGU0N2YwNTExOTc4YWFmNmFkNjBlMTYwMTA1YyIsInBhY2thZ2VfaWQiOiI3"
    "NDUiLCJlbWFpbCI6ImhlbHBAY2FuY2VyaW1hZ2luZ2FyY2hpdmUubmV0In0="
)
DEFAULT_TARGET = PROJECT_ROOT / "artifacts/habitats/external_validation/raw/prostate_fused_mri_pathology_tcia/pathology"


def bearer_token(context: str) -> str:
    connection = http.client.HTTPSConnection(HOST, timeout=60)
    query = urllib.parse.urlencode({"response_type": "code", "client_id": CLIENT_ID,
                                    "redirect_uri": "/aspera/faspex/token", "state": context,
                                    "context": context})
    connection.request("GET", f"/aspera/faspex/auth/authorize_public_link?&{query}")
    location = connection.getresponse().getheader("location") or ""
    code = urllib.parse.parse_qs(urllib.parse.urlparse(location).query)["code"][0]
    body = json.dumps({"code": code, "state": context, "grant_type": "authorization_code",
                       "client_id": CLIENT_ID, "redirect_uri": "/aspera/faspex/token"}).encode()
    request = urllib.request.Request(f"https://{HOST}/aspera/faspex/auth/token", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["access_token"]


def api(token: str, method: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"https://{HOST}/aspera/faspex/api/v5/{path}", method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def group_free_gb(path: Path) -> float:
    """Free space under the Lustre group hard limit, falling back to df."""
    try:
        out = subprocess.run(["lfs", "quota", "-g", str(os.getgid()), str(path)],
                             capture_output=True, text=True, timeout=120).stdout
        # Numbers follow the filesystem name, possibly on the next line:
        # kbytes quota limit grace files quota limit grace
        fields = out.split("grace", 2)[-1].split()
        numbers = fields[1:] if not fields[0].rstrip("*").isdigit() else fields
        used_kb, limit_kb = float(numbers[0].rstrip("*")), float(numbers[2])
        files_used, files_limit = float(numbers[4].rstrip("*")), float(numbers[6])
        if files_limit > 0 and files_limit - files_used < 5000:
            raise SystemExit(f"Group file-count quota nearly full ({files_used:.0f}/{files_limit:.0f})")
        if limit_kb > 0:
            return (limit_kb - used_kb) / 1024 ** 2
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        pass
    return shutil.disk_usage(path).free / 1024 ** 3


def directory_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 ** 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--link", default=FUSED_PATHOLOGY_LINK)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--ascp", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--rate", default="200m", help="ascp target rate (-l)")
    parser.add_argument("--min-free-gb", type=float, default=120.0)
    parser.add_argument("--max-gb", type=float, default=90.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    context = urllib.parse.parse_qs(urllib.parse.urlparse(args.link).query)["context"][0]
    package_id = json.loads(base64.b64decode(context))["package_id"]
    token = bearer_token(context)
    package = api(token, "GET", f"packages/{package_id}")
    spec = api(token, "POST", f"packages/{package_id}/transfer_spec/download?transfer_type=connect&type=received", {})
    args.target.mkdir(parents=True, exist_ok=True)
    free = group_free_gb(args.target)
    print(f"Package {package_id}: {package['title']!r}, {package['total_files']} files")
    print(f"Server {spec['remote_host']}:{spec['fasp_port']} source {spec['paths'][0]['source']!r}")
    print(f"Group quota free: {free:.0f} GB (required {args.min_free_gb:.0f}); stop at {args.max_gb:.0f} GB")
    if free < args.min_free_gb:
        raise SystemExit("Not enough quota; aborting before transfer")
    if args.dry_run:
        return
    if not (args.ascp and args.key and args.ascp.is_file() and args.key.is_file()):
        raise SystemExit("--ascp and --key are required for the transfer")

    env = os.environ | {"ASPERA_SCP_TOKEN": spec["token"], "ASPERA_SCP_COOKIE": spec["cookie"]}
    command = [str(args.ascp), "-i", str(args.key), "-P", str(spec["ssh_port"]), "-O", str(spec["fasp_port"]),
               "-l", args.rate, "-k", "2", "--policy=fair", "--mode=recv", f"--user={spec['remote_user']}",
               f"--host={spec['remote_host']}", "--overwrite=diff", "-d",
               spec["paths"][0]["source"], str(args.target)]
    process = subprocess.Popen(command, env=env)
    while process.poll() is None:
        time.sleep(60)
        size = directory_gb(args.target)
        print(f"{time.strftime('%H:%M:%S')} downloaded {size:.1f} GB", flush=True)
        if size > args.max_gb:
            process.terminate()
            raise SystemExit(f"Stopped: target exceeded {args.max_gb} GB")
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
