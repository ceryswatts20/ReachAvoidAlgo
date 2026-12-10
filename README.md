## Setup

- Have Python 3.13 and MikTex installed

### 1. Open a terminal

- On Windows, use PowerShell (run as administrator).
- On Linux/macOS, use your regular shell.

### 2. Navigate to project folder

Run commands from the repository root.

```powershell
cd "C:\Users\<YourName>\path\to\ReachAvoidAlgo"
```

### 3. Create a virtual enviroment and install required packages

- This creates a folder called `.venv` inside your project, activates it and installs the required packages.

#### Windows

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

#### Linux

```bash
py -3.13 -m venv .venv
source .venv\bin\activate
pip install -r requirements.txt
```

## Updating

When installing new packages make sure to update the `requirements.txt` file by running in the terminal:

```python
pip freeze > requirements.txt
```

## Repository layout

- `reach_avoid/` contains reusable computation modules and classes.
- `scripts/` contains runnable examples and implementation workflows.
- `data/parameters.txt` contains the robot and path parameters used by the examples.
- `assets/urdf/` contains the URDF model used by the animation scripts.
- The helper routines are a module (`helper_functions.py`), not a class.

The `ReachAvoidSet` API requires callers to state the units used by the path:

```python
from reach_avoid import ReachAvoidSet

reach_avoid_set = ReachAvoidSet(
    "data/parameters.txt",
    q_s,
    angle_unit="degrees",
)
```

## Running workflows

From the repository root, run scripts as modules so package imports resolve:

```powershell
python -m scripts.reach_avoid_set_computation
python -m scripts.reach_avoid_set_demo
python -m scripts.ras_acceleration_boundaries
python -m scripts.path_switching_demo
python -m scripts.switched_path_demo
python -m scripts.plot_partition
```

Animation and graph scripts can be run the same way, for example:

```powershell
python -m scripts.animations.translational_symmetries
python -m scripts.graphs.find_switching_points
```

## Running from Visual Studio Code

The repository includes project-specific VS Code configuration in `.vscode/settings.json` and `.vscode/launch.json`. These files are shared with anyone who clones the repository; they do not change your global VS Code settings or other projects.

### One-time setup

1. Open the **repository root folder** (`ReachAvoidAlgo`) in VS Code using **File > Open Folder**. Do not open only the `scripts/` folder; the workspace settings and package imports rely on the repository root being open.
2. Make sure the Python extension for VS Code is installed.
3. Select this repository's virtual environment:
   - Open the Command Palette with **Ctrl+Shift+P**.
   - Run **Python: Select Interpreter**.
   - Choose `.venv` (on Windows, usually `.venv\Scripts\python.exe`).

### Run a script

1. Open the script you want to run from `scripts/` (for example, `scripts/reach_avoid_set_computation.py`).
2. Click **Run Python File** in the editor's top-right corner. This uses the selected Python interpreter.

The workspace settings set the integrated terminal's working directory to the repository root and add the root to `PYTHONPATH` on Windows. This allows scripts to locate both `data/parameters.txt` and the `reach_avoid` package when run from VS Code. If a terminal was already open when you changed workspace settings, close it and create a new terminal.

### Debug with F5

Open the script, press **F5**, and select **Run active Python script** if prompted. This configuration in `.vscode/launch.json` runs the active file with the repository root as its working directory and on `PYTHONPATH`.

You can also run scripts from the VS Code terminal, opened at the repository root, using the module commands in [Running workflows](#running-workflows).
