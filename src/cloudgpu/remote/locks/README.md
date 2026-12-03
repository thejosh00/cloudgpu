Package locks (plan item 4.3): `<arch>/<app>.txt`, one per architecture (arm64, x64) and venv
(comfyui, ai-toolkit). Each is `pip freeze` output from a working venv, headed with the app pins
it was made for:

    # cloudgpu-lock pins: comfyui=<sha> comfyui-manager=<sha>
    # arch: arm64

A fresh venv or a rebuild installs the lock for its architecture when its pins header matches
remote/pins.json; a lock for other pins is never installed (the install goes unlocked and records
a new lock on the filesystem, <fs>/cloudgpu/locks/<arch>/<app>.txt, to be reviewed and copied
here). See src/cloudgpu/remote/locks.py.
