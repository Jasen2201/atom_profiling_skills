# On PYTHONPATH, loaded by every Python process of the tree. When RANK0_TOOL_ENV
# names a JSON file of environment variables (the ones rocprofv3 sets for its
# app), they are set only while starting the multiprocessing child whose name
# matches RANK0_PROC_NAME, so only that child loads the rocprofiler-sdk tool.
import json
import os
import re

if os.environ.get("RANK0_TOOL_ENV"):
    import multiprocessing.process as _mpp

    _start = _mpp.BaseProcess.start
    _name = re.compile(os.environ.get("RANK0_PROC_NAME", r"^ModelRunner0/"))

    def start(self):
        if not _name.search(self.name or ""):
            return _start(self)
        with open(os.environ["RANK0_TOOL_ENV"]) as f:
            add = json.load(f)
        saved = {k: os.environ.get(k) for k in add}
        os.environ.update(add)
        try:
            return _start(self)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    _mpp.BaseProcess.start = start
