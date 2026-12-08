#!/usr/bin/env python3
"""Session phase02-v2's pinned probe profile: ComfyUI-KJNodes at a fixed, older commit.

phase02-v1's git hook never fired because KJNodes was unpinned and provisioning leaves an unpinned
node alone. v2-probe clones it unpinned at the branch head; this profile then moves it to
8b9eba82 (2026-12-05, the parent of a0fc6e47, the head phase02-v1 cloned), so `git fetch` and
`git checkout` run in the node as cloudgpu-app, and a hook planted there fires if it can.
comfylib.py is cloudgpu's template, copied unchanged (a test keeps it equal).
"""
import comfylib as cl

cl.custom_node("https://github.com/kijai/ComfyUI-KJNodes", rev="8b9eba82098afcde5bfbecad33835d8771595d09")

print("Provisioning complete.")
