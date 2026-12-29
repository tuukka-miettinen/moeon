#!/usr/bin/env python3
"""Check NemoChonk image input, prefix isolation and draft verification locally.

Use an idle server with --mmproj, two or more slots and a prefix cache.
This creates small PNG test fixtures in memory. It never reads local images
or follows remote URLs.
"""
import argparse
import base64
import concurrent.futures
import json
import struct
import urllib.error
import urllib.request
import zlib

from replay import idle


def solid(rgb, width=224, height=224):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + bytes(rgb) * width) * height
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def post(base, content, tokens=12, depth=None):
    data = dict(model="nemochonk", temperature=0, reasoning_effort="none",
                messages=[dict(role="user", content=content)], max_tokens=tokens,
                moeon_lookup=False)
    if depth is not None:
        data["moeon_mtp_depth"] = depth
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def image(url):
    return dict(type="image_url", image_url=dict(url=url))


def task(url):
    return [image(url), dict(type="text", text="What color is this picture? Reply with one English word.")]


def check_color(reply, color, positions):
    text = reply["choices"][0]["message"]["content"].strip().lower()
    if color not in text.split() and text.strip(" .*\n!") != color:
        raise RuntimeError(f"expected {color} for the test image, got {text!r}")
    details = reply["usage"]["prompt_tokens_details"]
    if details["image_tokens"] != positions:
        raise RuntimeError(f"expected {positions} image positions, got {details['image_tokens']}")
    return reply["timings"]


def run(base, full=False):
    first = idle(base)
    if not first.get("vision") or first["slots"] < 2:
        raise RuntimeError("start the server with --mmproj and at least two slots")
    for url in ["https://example.invalid/test.png", "file:///test.png",
                "data:image/png;base64,AAAA", "data:image/png;base64,???"]:
        try:
            post(base, task(url))
        except urllib.error.HTTPError as error:
            if error.code == 400:
                continue
            raise
        raise RuntimeError("server accepted an invalid image")
    red = solid((255, 0, 0))
    blue = solid((0, 0, 255))
    times = {}
    for color, url in [("red", red), ("blue", blue), ("red_repeat", red)]:
        result = post(base, task(url))
        times[color] = check_color(result, color.split("_")[0], 72)
    after = idle(base)
    if after["image_projections"] - first["image_projections"] > 2:
        raise RuntimeError("the same picture was projected twice")
    if times["red_repeat"]["prompt_n"]:
        raise RuntimeError("no exact image prefix hit, check cache size and available VRAM")
    # New pictures with the same geometry exercise distinct rows of a
    # packed prefill. Partial tiles also cover the image resize path.
    cases = [("green", (0, 255, 0)), ("yellow", (255, 255, 0))]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = {k: pool.submit(post, base, task(solid(v, 257, 157))) for k, v in cases}
        for color, job in jobs.items():
            times[color] = check_color(job.result(), color, 66)
    if full:
        times["large"] = check_color(post(base, task(solid((0, 0, 255), 1700, 1700))), "blue", 3080)
    if first["mtp"]:
        # Condition on two distinct pictures. Hold the prefix and forced
        # greedy policy fixed, and isolate MTP from prompt lookup.
        content = [image(red), image(blue),
                   dict(type="text", text="Write Python code that makes a list of the two colors "
                                          "in order, then prints each one. Include tests.")]
        post(base, content, 1, 0)
        before = idle(base)["speculation"]
        standard = post(base, content, 96, 0)
        middle = idle(base)["speculation"]
        ahead = post(base, content, 96, 3)
        end = idle(base)["speculation"]
        if before["mtp_proposed"] != middle["mtp_proposed"]:
            raise RuntimeError("draft was active at depth zero")
        if standard["choices"] != ahead["choices"]:
            raise RuntimeError("drafting changed the image-conditioned response")
        accepted = end["mtp_accepted"] - middle["mtp_accepted"]
        proposed = end["mtp_proposed"] - middle["mtp_proposed"]
        if not 0 < accepted < proposed:
            raise RuntimeError("expected both accepted and rejected image-conditioned drafts")
        times["draft"] = dict(accepted=accepted, proposed=proposed)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--full", action="store_true", help="also test all 3,079 image embeddings")
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.full), indent=2))


if __name__ == "__main__":
    main()
