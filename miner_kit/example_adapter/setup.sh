#!/usr/bin/env bash
# Runs once, as root inside the setup container, with network. Install packages and download weights here
# (pin every revision). $SIM is your workspace, $SIM/model holds these files.
set -euo pipefail
# This example reuses the Python 3.12 venv the validator puts into the workspace.
uv pip install -q --python "$SIM/hvenv/bin/python" "numpy>=2,<3" "opencv-python-headless>=4.10,<5"
"$SIM/hvenv/bin/python" -c "import cv2, numpy; print('ready', cv2.__version__, numpy.__version__)"
