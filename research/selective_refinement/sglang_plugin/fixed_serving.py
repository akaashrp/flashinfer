from collections import Counter
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import time


MODE = "fixed-serving-v1"
ROLES = ("G16", "P5")
TARGET = (32, 40)
COMMON = (16, 24)
TRACE_SHA = ""  # SHA-256 of the request trace
OFFSET = 508559360


def assignment(role, width):
    if width in TARGET:
        return role, role
    if width in COMMON:
        return "P5", "P5"
    return "P5", "ord"


def install(lp, env):
    role = env.get("E294_OFFICIAL_SERVING_ROLE")
    k, heads = lp.K, lp.TH()
    if (
        env.get("E294_OFFICIAL_FIXED_PAIR") != MODE
        or role not in ROLES
        or lp.LP_FIXED != role
        or not lp.NATIVE3
        or k.COHORT_ORDER
        or lp.NCHECK["n"]
        or heads.LP_SPLIT_W != (*COMMON, *TARGET)
    ):
        raise RuntimeError(
            "Fixed serving requires the approved rank-synchronous native graph book and role"
        )
    heads.assign = lambda width, _: assignment(role, width)
    lp.REC.update(fixed_pair_role=role, fixed_pair_mode=MODE)


def load(path):
    return json.loads(path.read_bytes())


def verify_arm(directory, role, strict_startup):
    signatures = []
    for rank in (0, 1):
        root = directory / f"rank{rank}"
        state = load(root / "e294lp.json")
        startup = strict_startup(state, load(root / "memory-on.json")["heads"])
        if (
            startup
            or state["fixed"] != role
            or state.get("fixed_pair_role") != role
            or state.get("fixed_pair_mode") != MODE
            or state.get("natural_checks")
        ):
            raise RuntimeError(
                f"Rank {rank} differs from the fixed native route: {startup}"
            )
        recovery = load(root / "selective-recovery.json")
        if not recovery["ok"] or recovery["rank"] != rank:
            raise RuntimeError(
                f"Rank {rank} failed the retained forced selective recovery"
            )
        step = load(root / "steptime.json")
        if step["skipped"] or step["pending"]:
            raise RuntimeError(f"Rank {rank} has an incomplete step journal")
        seen = {}
        counts = Counter()
        for values in step["records"]:
            row = dict(zip(step["fields"], values, strict=True))
            sid, width = row["step_id"], row["M"]
            if sid in seen:
                raise RuntimeError(f"Rank {rank} has repeated step {sid}")
            seen[sid] = [
                width,
                row["r"],
                row["mode"],
                row["assign"],
                row["graph"],
                row["ineligible"],
            ]
            if row["ineligible"]:
                if (
                    row["mode"] != "stock"
                    or row["assign"] is not None
                    or row["selected"]
                    or row["graph"]
                    or row["mono_pub_ns"] is not None
                ):
                    raise RuntimeError(
                        f"Rank {rank} did not delegate step {sid} before native publication"
                    )
            elif (row["assign"], row["mode"]) != assignment(role, width) or row[
                "check"
            ]:
                raise RuntimeError(f"Rank {rank} ran a different policy at step {sid}")
            elif width in (*COMMON, *TARGET):
                if (
                    not row["graph"]
                    or not row["selected"]
                    or not row["mono_pub_ns"]
                    or not row["mono_head_ns"]
                ):
                    raise RuntimeError(
                        f"Rank {rank} did not run a live native graph at step {sid}"
                    )
                counts[width] += 1

        start, end = state["native_rng"][0], state["native_rng"][-1]
        pub = {
            "P5": sum(counts.values())
            if role == "P5"
            else sum(counts[m] for m in COMMON),
            "G16": sum(counts[m] for m in TARGET) if role == "G16" else 0,
            "L": 0,
        }
        calls = dict(zip(("psr", "gfz", "ext"), pub.values(), strict=True))
        by_width = {
            str(m): {
                "psr": counts[m] if assignment(role, m)[1] == "P5" else 0,
                "gfz": counts[m] if assignment(role, m)[1] == "G16" else 0,
                "ext": 0,
            }
            for m in (*COMMON, *TARGET)
        }
        if (
            not all(counts[m] for m in TARGET)
            or start["fi_off"] != OFFSET
            or any(start["pub"].values())
            or any(start["calls"].values())
            or end["check"]["done"] != 0
            or end["pub"] != pub
            or end["calls"] != calls
            or end["calls_by_width"] != by_width
            or end["fi_off"] - OFFSET != state["ext_offset_step"] * sum(pub.values())
        ):
            raise RuntimeError(
                f"Rank {rank} fixed route, native draw counts, or offset did not reconcile"
            )
        signatures.append(
            (
                seen,
                {
                    "role": role,
                    "width_counts": {str(m): counts[m] for m in (*COMMON, *TARGET)},
                    "publications": pub,
                    "draws": calls,
                    "offset": end["fi_off"],
                    "dense_recovery": end["dense_calls"],
                },
            )
        )
    if signatures[0] != signatures[1]:
        raise RuntimeError(
            "Ranks disagree about fixed routes, workload steps or native draws"
        )
    return signatures[0][1]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def released(gpus, timeout=30):
    selected = [x.strip().lower() for x in gpus.split(",")]
    if len(set(selected)) != 2:
        raise RuntimeError(f"Fixed lifetimes need two unique GPU UUIDs: {gpus}")
    deadline = time.monotonic() + timeout
    while True:
        memory = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpus,
                "--query-gpu=uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        contexts = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            text=True,
        )
        measured = {
            r[0].strip().lower(): int(r[1]) for r in csv.reader(memory.splitlines())
        }
        active = set(x.strip().lower() for x in contexts.splitlines())
        if measured == dict.fromkeys(selected, 0) and not active.intersection(selected):
            return [0, 0]
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Previous fixed-policy server did not release both GPUs: {measured}"
            )
        time.sleep(1)
