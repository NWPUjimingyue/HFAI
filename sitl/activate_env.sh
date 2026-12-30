# Activate a ROS 2 environment made by install_env.py (or micromamba) without conda:
#   source activate_env.sh ENV_PREFIX
export CONDA_PREFIX="$1"
export PATH="$CONDA_PREFIX/bin:$PATH"
for f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do . "$f"; done
