"""Check the local vLLM endpoint and choose a GPU for a new server."""

import csv
import http.client
import json
import os
import subprocess
import sys


def model_is_served(port: int, model: str) -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        try:
            connection.connect()
        except ConnectionRefusedError:
            return False
        connection.request("GET", "/v1/models", headers={
            "Authorization": f"Bearer {os.getenv('VLLM_API_KEY', 'EMPTY')}",
        })
        response = connection.getresponse()
        if response.status == 200:
            payload = json.loads(response.read())
            if any(row.get("id") == model for row in payload["data"]):
                return True
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
        pass
    finally:
        connection.close()
    raise SystemExit(f"Port {port} is occupied. Could not confirm that it serves {model}.")


def idle_gpu() -> str:
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True,
        ).splitlines()

    try:
        busy = {row.strip() for row in query("--query-compute-apps=gpu_uuid")}
        minimum_free = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.80"))
        candidates = [
            (int(free), uuid) for uuid, total, free in csv.reader(
                query("--query-gpu=uuid,memory.total,memory.free"), skipinitialspace=True,
            ) if uuid not in busy and int(free) >= int(total) * minimum_free
        ]
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise SystemExit("Could not check GPU availability with nvidia-smi.") from exc
    if not candidates:
        raise SystemExit("No idle GPU has enough free memory to start vLLM.")
    return max(candidates)[1]


def main(port: int, model: str) -> None:
    if model_is_served(port, model):
        print(f"{model} is already served on port {port}.", file=sys.stderr)
        return
    device = os.getenv("CUDA_VISIBLE_DEVICES")
    if device in {"", "-1"}:
        raise SystemExit("CUDA_VISIBLE_DEVICES disables GPU access.")
    print(idle_gpu() if device is None else device)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
