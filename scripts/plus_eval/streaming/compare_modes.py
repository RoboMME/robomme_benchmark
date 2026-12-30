"""Compare the serial and streaming runs of run_code_as_memory.py: compare_modes.py OUTPUT"""

import json
from pathlib import Path
import sys

import numpy as np


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    root = Path(sys.argv[1])
    header = ("episode", "serial", "streaming", "steps", "repeated", "median ms", "longest ms",
              "first difference")
    print("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    serial_success = streaming_success = same = steps = repeated = pairs = 0
    for folder in sorted((root / "streaming").iterdir()):
        other = root / "serial" / folder.name
        needed = (folder / "episode/result.json", other / "episode/result.json",
                  folder / "streaming/result.json")
        if not all(path.exists() for path in needed):
            print(f"| {folder.name} | not finished, or the setup failed |" + " |" * 6)
            continue
        serial, streaming = (json.loads((p / "episode/result.json").read_text())
                             for p in (other, folder))
        simulator = json.loads((folder / "streaming/result.json").read_text())
        a, b = rows(other / "policy_steps.jsonl"), rows(folder / "policy_steps.jsonl")
        think = [row["think_ms"] for row in b[1:]]  # The first action is not timed.
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x["action"] != y["action"]),
                     None if len(a) == len(b) else min(len(a), len(b)))
        print(f"| {folder.name} | {serial['status']} | {streaming['status']} | {simulator['steps']} | "
              f"{simulator['repeated_steps']} | {np.median(think):.0f} | {max(think):.0f} | "
              f"{'none' if first is None else first} |")
        pairs += 1
        serial_success += serial["success"]
        streaming_success += streaming["success"]
        same += serial["success"] == streaming["success"]
        steps += simulator["steps"]
        repeated += simulator["repeated_steps"]
    print(f"\n{pairs} pairs: serial {serial_success}, streaming {streaming_success} successes; same "
          f"outcome in {same}. Repeated {repeated} of {steps} steps ({repeated / max(steps, 1):.2%}).")


if __name__ == "__main__":
    main()
