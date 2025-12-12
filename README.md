# GA-dev


Temporary tutorial for how to install GA during development.


Since Chris is using GHA for testing, during development we need to run the test manually.

Based on ci.yaml, we can see the steps to run the test.

First, we need to create a conda environment with specific Python verison (3.13).

--- 

##  1. Create conda environment

I include a file called environment.yml for the repo root. (I will move when we submit)

```bash
conda env create -f environment.yml
conda activate ga-env
```

## 2. Install GA in editable mode

pip install GA in editable mode so that changes in the code are reflected without re-installation.

```bash
pip install -e .
```

Now you can include `import GA` in your scripts and it will refer to the code in your development directory.

## 3. Run the same commands as in ci.yaml

```bash
cd GA/tests
pytest
```

```bash
cd GA/tests
python assess.py
```

