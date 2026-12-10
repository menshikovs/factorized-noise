"""Turn the head and tail of a command log into a GitHub Actions error annotation.

Usage: python tools/ci_annotate.py LOGFILE TITLE [error|warning|notice]

Annotations are visible in the run summary and through the public check-runs API, which makes failures
diagnosable without downloading the full job log. Output is truncated; the complete log stays in the job.
"""

import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
limit = 3000
shown = text if len(text) <= 2 * limit else text[:limit] + "\n[...]\n" + text[-limit:]
shown = shown.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
level = sys.argv[3] if len(sys.argv) > 3 else "error"
print(f"::{level} title={sys.argv[2]}::{shown}")
