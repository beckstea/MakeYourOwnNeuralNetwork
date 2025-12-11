# Run with jupyter lab
# https://chatgpt.com/share/693a30a3-9d00-8007-bcd9-9b5d6279c1b8
# Dataset download since large training file won't fit in Github: https://github.com/phoebetronic/mnist/blob/main/mnist_test.csv.zip

sudo apt install python3-full python3-venv
mkdir -p ~/pvenvs
python3 -m venv ~/venvs/jupyter
source ~/venvs/jupyter/bin/activate
pip install --upgrade pip
pip install notebook jupyterlab
jupyter-lab
