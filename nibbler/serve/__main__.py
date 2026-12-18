"""python -m nibbler.serve [--model REPO_OR_DIR] [mlx_lm.server options]: runs nx2_server.py as a script."""
import os
import runpy

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nx2_server.py"), run_name="__main__")
