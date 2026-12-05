"""`cloudgpu check`: run a session file of steps against one instance, always tear down, leave a verdict.

session.py parses and validates the TOML (the local-step allowlist lives there), runner.py runs the
steps and owns teardown, transcript.py writes redacted per-step transcripts, verdict.py the verdict.
"""
