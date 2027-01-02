#!/usr/bin/env python3
"""Check NemoChonk image input, prefix isolation and draft verification locally.

Use an idle server with --mmproj, two or more slots and a prefix cache.
This creates small PNG test fixtures in memory. It never reads local images
or follows remote URLs.
"""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import secrets
import struct
import time
import urllib.error
import urllib.request
import zlib

from draft import check_drafting
from interleave import check_history, log_prompt, prime
from replay import get, idle


def solid(rgb, width=224, height=224):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + bytes(rgb) * width) * height
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def post(base, content, tokens=12, depth=None, *, timeout=600, history=()):
    data = dict(model="nemochonk", temperature=0, reasoning_effort="none",
                messages=[*history, dict(role="user", content=content)], max_tokens=tokens,
                moeon_lookup=False)
    if depth is not None:
        data["moeon_mtp_depth"] = depth
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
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
        # Small, distinct pictures can share one projector pass. Each
        # attention window must stop at its own image boundary. Include
        # a repeated picture in the middle to check the output mapping.
        tiles = [image(solid(rgb)) for rgb in [(245, 0, 0), (0, 245, 0),
                                               (0, 0, 245), (250, 0, 0)]]
        ask = dict(type="text", text="Name the color of only the LAST picture. Answer in one word.")
        before = idle(base)["image_projections"]
        for key, order, color in [("tiles", (0, 1, 0, 3, 2), "blue"),
                                  ("reordered", (0, 1, 0, 2, 3), "red")]:
            reply = post(base, [*(tiles[i] for i in order), ask])
            times[key] = check_color(reply, color, 5 * 72)
        if idle(base)["image_projections"] - before > len(tiles):
            raise RuntimeError("reprojected a repeated tile")
        large = solid((0, 0, 255), 1700, 1700)
        times["large"] = check_color(post(base, task(large)), "blue", 3080)
        # Replay an agent's tool result. Four copies of the same pixels
        # cost four sets of positions but need just one smaller projection.
        history = [dict(role="user", content="Read the four pictures."),
                   dict(role="assistant", tool_calls=[dict(id="read1", type="function",
                        function=dict(name="read", arguments="{}"))]),
                   dict(role="tool", tool_call_id="read1", content=[image(large)] * 4)]
        before = idle(base)["image_projections"]
        for key, question in [("four", "What color are the pictures?"),
                              ("followup", "What color is the last picture?")]:
            reply = post(base, question + " Reply with one English word.", history=history)
            times[key] = check_color(reply, "blue", 4 * 44 * 45)
        if idle(base)["image_projections"] - before > 1:
            raise RuntimeError("reprojected identical resized images")
        times["large_repeat"] = check_color(post(base, task(large)), "blue", 3080)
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


def with_history(args):
    """Keep the text prefix fixed and alternate images and draft depths."""
    before = idle(args.base)
    if not (before.get("vision") and before["mtp"]):
        raise RuntimeError("this check requires both --mmproj and an MTP head")
    if not (1024 <= args.history <= get(args.base, "/health")["max_ctx"] - 128):
        raise ValueError("use at least 1,024 tokens and leave 128 for the image, question and reply")
    original = prime(args, reuse=args.reuse_history)
    messages, code = log_prompt(args.marker, args.history)
    log = messages[0]["content"].rsplit("\n", 1)[0] + "\n"
    question = ("What color is the image? Answer with only its uppercase English color name, "
                "a hyphen, and the six-digit build approval code.")
    pictures = {"red": solid((255, 0, 0)), "blue": solid((0, 0, 255))}
    choices, rows = {}, []
    for color, depth in [("red", 0), ("blue", 3), ("red", 3), ("blue", 0)]:
        content = [dict(type="text", text=log), image(pictures[color]), dict(type="text", text=question)]
        start = time.monotonic()
        reply = post(args.base, content, 32, depth, timeout=14400 if args.history >= 262144 else 600)
        elapsed = time.monotonic() - start
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"]["content"].strip() != f"{color.upper()}-{code}":
            raise RuntimeError(f"incorrect image or code for {color} at depth {depth}")
        details = reply["usage"]["prompt_tokens_details"]
        if details["image_tokens"] != 72:
            raise RuntimeError("expected 72 image positions")
        t = reply["timings"]
        check_history(args.history, t["cache_n"], through=args.history + 96)
        check_drafting(str(depth), t["predicted_n"] - 1, t["decode_passes"], t["speculation"])
        if color in choices and (t["prompt_n"] or choice != choices[color]):
            raise RuntimeError(f"expected a complete prefix hit and identical choice on repeated {color}")
        choices[color] = choice
        digest = hashlib.sha256(json.dumps(choice, sort_keys=True).encode()).hexdigest()
        rows.append(dict(color=color, depth=depth, wall_s=elapsed, correct=True,
                         reply_sha256=digest, timing=t, usage=reply["usage"]))
    after = idle(args.base)
    projections = after["image_projections"] - before["image_projections"]
    if projections > len(pictures):
        raise RuntimeError("an image was projected more than once")
    return dict(marker=args.marker, history=args.history, initial=original,
                projections=projections, replies=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="also test a full grid and four-image history")
    mode.add_argument("--history", type=int, help="instead test images and draft verification after a cached log")
    parser.add_argument("--marker", type=int, help="six-digit log identifier for --history")
    parser.add_argument("--reuse-history", action="store_true", help="require an existing log with the same marker")
    args = parser.parse_args()
    if args.history is None:
        if args.reuse_history or args.marker is not None:
            parser.error("--marker and --reuse-history require --history")
        result = run(args.base, args.full)
    else:
        if args.marker is None:
            if args.reuse_history:
                parser.error("--reuse-history requires the original --marker")
            args.marker = secrets.randbelow(1000000)
        if not 0 <= args.marker <= 999999:
            parser.error("use a marker from 0 to 999999")
        result = with_history(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
