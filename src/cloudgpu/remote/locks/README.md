Package locks (plan item 4.3): `<arch>/<app>.txt`, one per architecture (arm64, x64) and venv
(comfyui, ai-toolkit). Each is `pip freeze` output from a working venv, headed with the app pins
it was made for:

    # cloudgpu-lock pins: comfyui=<sha> comfyui-manager=<sha>
    # arch: arm64

A fresh venv or a rebuild installs the lock for its architecture when its pins header matches
remote/pins.json; a lock for other pins is never installed (the install goes unlocked and records
a new lock on the filesystem, <fs>/cloudgpu/locks/<arch>/<app>.txt, to be reviewed and copied
here with `cloudgpu lock pull <config> <app>`, which writes only that one lock). `cloudgpu lock show`
says which locks here match the current pins. See src/cloudgpu/remote/locks.py and
src/cloudgpu/local/locks.py.

Custom nodes' requirements (comfylib) install with the ComfyUI lock in effect for the
architecture as a pip constraint (`node_constraints` in src/cloudgpu/remote/locks.py).
