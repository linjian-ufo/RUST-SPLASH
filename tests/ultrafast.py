"""Check DFLASH3-NB counters on a fresh, idle, local vision server (Python 3.10+)."""
import argparse
import base64
import http.client
import json
import os
from pathlib import Path
import struct
import time
import zlib


def default_key():
    override = os.getenv("SPLASH_API_KEY_FILE")
    if override:
        return Path(override)
    if os.name == "nt":
        home = Path(os.environ["APPDATA"])
    else:
        home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home()/".config")
    return home / "RUST-SPLASH" / "api-key.txt"


def swatch(red):
    """Deterministic RGB fixtures. Red and blue have identical dimensions."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    color = b"\xff\0\0" if red else b"\0\0\xff"
    pixels = (b"\0" + color * 512) * 512
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 512, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def run(port, key_file, mask):
    key = key_file.read_text(encoding="utf-8-sig").strip()

    def call(route, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        try:
            data = json.dumps(body).encode() if body is not None else None
            conn.request("POST" if data is not None else "GET", route, data, {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            })
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{route} returned HTTP {response.status}")
            return json.load(response)
        finally:
            conn.close()

    def stats():
        for _ in range(100):
            info = call("/v1/stats")
            if not info["queue"]["running"]:
                return info
            time.sleep(.025)
        raise RuntimeError("Expected an idle server")

    initial = stats()
    drafter = initial["drafter"]
    if "DFLASH3-NB" not in (drafter.get("label"), drafter.get("checkpoint")):
        raise RuntimeError("Load the indexed CUDA DFLASH3-NB checkpoint first")
    before = initial["splash"]["ultrafast"]
    if before["mask"] != mask:
        raise RuntimeError(f"Expected mask {mask}, received {before['mask']}")
    if not initial["has_vision"]:
        raise RuntimeError("Use a profile with a matching vision projector")

    def ask(content, cap=24):
        reply = call("/v1/chat/completions", {
            "model": initial["model"], "messages": [{"role": "user", "content": content}],
            "temperature": 0, "seed": 127, "enable_thinking": False, "max_tokens": cap,
            "stream": False,
        })
        return (reply["choices"][0]["message"]["content"] or "").lower()

    ask("Write a Python example that implements a moving average and explain it.", 160)
    for i, color in enumerate(["red", "blue"] * 4):
        prompt = (chr(65+i) + " " + " east west north south" * 128
                  + "\nOnly output this color in English: " + color + ".")
        if color not in ask(prompt):
            raise RuntimeError(f"Unexpected same-length answer at position {i}")
    for i, color in enumerate(["red", "blue", "blue", "red"]):
        parts = [
            {"type": "text", "text": f"Q{i}: What color is this image? One English word."},
            {"type": "image_url", "image_url": {"url": swatch(color == "red")}},
        ]
        if color not in ask(parts):
            raise RuntimeError(f"Unexpected image answer at position {i}")
    final = stats()
    after = final["splash"]["ultrafast"]
    if final["model"] != initial["model"] or after["mask"] != mask:
        raise RuntimeError("Server profile changed during this check")
    checks = {1: "joint_hits", 2: "mapped_rounds", 4: "prefill_hits", 8: "image_hits"}
    delta = {k: after[k] - before[k] for k in checks.values()}
    print(json.dumps({"mask": mask, "changes": delta}, indent=2))
    for bit, field in checks.items():
        if (mask & bit and delta[field] < (2 if bit == 8 else 1)) or (not mask & bit and delta[field]):
            raise RuntimeError(f"Unexpected {field}. Check graph support, offload, "
                               "mapped PLE and the active tree policy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--mask", type=int, choices=range(16), default=15)
    args = parser.parse_args()
    run(args.port, args.key_file or default_key(), args.mask)
