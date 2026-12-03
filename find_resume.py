"""Find a compatible unfinished AutoTune run for the standard Windows launcher."""
import hashlib
import json
import pathlib
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_resume(input_dir, output_dir):
    paths = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() == ".pdf")
    if not paths:
        return None
    current = {p.name: digest(p) for p in paths}
    reports = sorted(output_dir.glob("multi-*/report.json"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    for path in reports:
        try:
            r = json.loads(path.read_text(encoding="utf-8-sig"))
            if r.get("stage") == "complete":
                continue
            config = r["config"]
            previous = {m["file"]: m["sha256"] for m in config["manifest"]}
            if current != previous:
                continue
            # The launcher uses the standard training settings. The optimizer
            # performs the final exact configuration and warm-start check.
            if (config.get("seed") != 42 or config.get("mode") != "auto"
                or config.get("consensus") != .8 or config.get("match_iou") != .55
                or config.get("reference") != "auto"
                or config.get("name") != "СМГС - MultiDoc"
                or config.get("validation") != "all"
                or any(len(m["train"]) != min(5, max(1, m["count"]-1))
                       for m in config["manifest"])
                or len(r.get("trials", [])) > 100):
                continue
            return path.parent.resolve()
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


if __name__ == "__main__":
    try:
        result = find_resume(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
        if result is not None:
            print(result)
    except (OSError, IndexError) as exc:
        print(f"Checkpoint search failed: {exc}", file=sys.stderr)
        sys.exit(1)
