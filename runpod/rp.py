"""Small RunPod client for Part 2 (GraphQL API). Reads RUNPOD_API_KEY from .env and
never prints it.

    python runpod/rp.py price            # RTX 4090 Secure Cloud on-demand price and stock
    python runpod/rp.py account          # balance, spend per hour, pods
    python runpod/rp.py create           # one RTX 4090, Secure Cloud, on demand
    python runpod/rp.py status <pod_id>  # state, uptime, SSH address
    python runpod/rp.py terminate <pod_id>
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

URL = "https://api.runpod.io/graphql"
GPU = "NVIDIA GeForce RTX 4090"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def key() -> str:
    for line in (Path(__file__).resolve().parents[1] / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("RUNPOD_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("RUNPOD_API_KEY not in .env")


def gql(query: str, variables: dict | None = None) -> dict:
    req = urllib.request.Request(URL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key()}",
                                          "User-Agent": "tracking-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode()[:500]}")
    if out.get("errors"):
        raise SystemExit("API error: " + json.dumps(out["errors"])[:800])
    return out["data"]


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "price":
        d = gql("""query($id: String) { gpuTypes(input: {id: $id}) { id displayName memoryInGb secureCloud securePrice
                   lowestPrice(input: {gpuCount: 1, secureCloud: true}) { uninterruptablePrice stockStatus } } }""", {"id": GPU})
    elif cmd == "account":
        d = gql("""query { myself { clientBalance currentSpendPerHr
                   pods { id name desiredStatus costPerHr gpuCount machine { gpuDisplayName } } } }""")
    elif cmd == "create":
        d = gql("""mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) {
                   id name costPerHr desiredStatus machine { gpuDisplayName } } }""",
                {"input": {"cloudType": "SECURE", "gpuCount": 1, "gpuTypeId": GPU, "name": "tracking-research-part2",
                           "imageName": IMAGE, "containerDiskInGb": 40, "volumeInGb": 80, "volumeMountPath": "/workspace",
                           "ports": "22/tcp", "startSsh": True, "supportPublicIp": True}})
    elif cmd == "status":
        d = gql("""query($id: String!) { pod(input: {podId: $id}) { id name desiredStatus costPerHr
                   runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } }""", {"id": sys.argv[2]})
    elif cmd == "terminate":
        d = gql("""mutation($id: String!) { podTerminate(input: {podId: $id}) }""", {"id": sys.argv[2]})
    else:
        raise SystemExit(__doc__)
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
