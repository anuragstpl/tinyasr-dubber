import shutil
import sys

import uvicorn

PORT = 8770
for tool in ("ffmpeg", "ffprobe"):
    if not shutil.which(tool):
        sys.exit(f"{tool} was not found. Install ffmpeg and make sure it is on PATH.")
print(f"Dubber: open http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
uvicorn.run("dubber.server:app", host="127.0.0.1", port=PORT, log_level="warning")
