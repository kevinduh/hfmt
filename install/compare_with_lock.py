"""Compare the environment this Python belongs to with a requirements.lock, and print what is installed.

    env/<name>/bin/python install/compare_with_lock.py install/envs/<name>/requirements.lock

Prints one `package==version` line per installed package. Exits with an error if a locked package is missing,
has another version, or is loaded from outside the environment. Packages that aren't in the lock (pip and what
conda installs with it, compiled ones from build.sh) are only named on stderr.
"""

import importlib.metadata
import re
import sys
from pathlib import Path


def normalize(name):
    """The package name as pip compares it: lower case, with - for runs of - _ ."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path):
    """{package: version} of the lock's `package==version` lines; comments and pip options are skipped."""
    pins = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            name, _, version = line.partition("==")
            pins[normalize(name)] = version.strip()
    return pins


def main(lock_path):
    pins = read_lock(lock_path)
    installed = {normalize(d.metadata["Name"]): d for d in importlib.metadata.distributions()}
    problems = []
    for name, version in sorted(pins.items()):
        if name not in installed:
            problems.append(f"{name}: not installed, the lock has {version}")
        elif installed[name].version != version:
            problems.append(f"{name}: {installed[name].version} installed, the lock has {version}")
    prefix = Path(sys.prefix).resolve()
    for name, dist in sorted(installed.items()):
        location = Path(dist.locate_file("")).resolve()
        if not location.is_relative_to(prefix):
            problems.append(f"{name}: loaded from outside the environment ({location})")
        print(f"{name}=={dist.version}")
    extra = sorted(set(installed) - set(pins))
    if extra:
        print("Not in the lock: " + ", ".join(extra), file=sys.stderr)
    if problems:
        sys.exit("The environment differs from the lock:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main(sys.argv[1])
