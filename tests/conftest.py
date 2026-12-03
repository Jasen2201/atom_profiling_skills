import sys

import pytest

# A stand-in for `ssh [options] host command...`: drops the options and the
# host and runs the command locally. The clock-offset stamp loop's output gets
# the skew in ns (argv[1]) added to each stamp; any other command's stdio
# passes through unchanged, so rsync's protocol runs over it. Each stamp is
# taken inside its round trip, whose length grows with host load, so a test
# bounds the measured offset's error by `uncertainty_us` (half that trip), not
# by a fixed tolerance.
FAKE_SSH = """\
import os, subprocess, sys
skew, args = int(sys.argv[1]), sys.argv[2:]
while args[0].startswith("-"):
    args = args[2:] if args[0] in ("-o", "-l", "-p") else args[1:]
command = " ".join(args[1:])
if "time.time()" not in command:
    os.execvp("sh", ["sh", "-c", command])
loop = subprocess.Popen(["sh", "-c", command], stdout=subprocess.PIPE)
for line in loop.stdout:
    sys.stdout.write(f"{int(line) + skew}\\n")
    sys.stdout.flush()
"""


@pytest.fixture
def fake_ssh(monkeypatch, tmp_path_factory):
    """Call with a skew in ns to point `atomprof.SSH` at the local fake."""
    script = tmp_path_factory.mktemp("fake_ssh") / "ssh.py"
    script.write_text(FAKE_SSH)

    def use(skew_ns=0):
        monkeypatch.setattr("atomprof.SSH", [sys.executable, str(script), str(skew_ns)])

    return use
