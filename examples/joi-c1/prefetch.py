"""Download the big files in parallel to where turbo_assets.download() looks for them (same repo, revision, hash
checks happen in the installer afterwards)."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
import turbo_assets as t  # noqa: E402

profile = sys.argv[1]
jobs = []
for key in [*t.groups("upload", profile), "gguf"]:
    if key == "layers":
        continue
    for name in t.ASSETS[key]:
        if name == t.QUICKSR_NAME or (t.local(name).exists() and t.local(name).stat().st_size > 1024):
            continue
        if not t.selected(name, None, False):
            continue
        if t.joi_asset(name):
            jobs.append((*t.model_source(name), name))
        elif key == "gguf":
            jobs.append((t.GGUF_REPO, t.GGUF_REV, Path(name).name))
        elif key == "vae":
            jobs.append((t.H3_REPO, t.H3_REV, name.removeprefix("models/MiniMax-H3/")))
        elif key == "qwen":
            jobs.append((t.H3_REPO, t.H3_REV, t.SHARD if name == t.VISION else "text_encoder/" + Path(name).name))
jobs = sorted(set(jobs))
print("prefetch", len(jobs), "files", flush=True)


def fetch(job):
    """One line per finished file with its speed: a slow node or a hung download shows in the setup log."""
    began = time.monotonic()
    path = t.download(*job)
    took, mb = max(time.monotonic() - began, 0.1), path.stat().st_size / 1e6
    print(f"{time.strftime('%H:%M:%S')} have {path.name}: {mb:.0f} MB in {took:.0f} s, {mb / took:.0f} MB/s", flush=True)


with ThreadPoolExecutor(5) as ex:
    list(ex.map(fetch, jobs))
