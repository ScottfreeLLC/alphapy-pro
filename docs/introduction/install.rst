Installation
============

AlphaPy Pro requires Python 3.12 or higher. You can install it directly
from the source repository or via pip after it's published.

Development Installation
------------------------

To install AlphaPy Pro for development, clone the repository and install
in editable mode::

    git clone https://github.com/ScottFreeLLC/alphapy-pro.git
    cd alphapy-pro
    pip install -c constraints.txt -e ".[dev]"

The constraints select a patched Pillow source build. Install a C compiler
and the development headers for JPEG and zlib before building.

Build the documentation from the repository root with Python 3.13 or later::

    python -m pip install -r docs/requirements.txt
    python -m sphinx -b html docs docs/_build/html

Dependencies
------------

AlphaPy Pro will automatically install the following core dependencies:

* **Data Processing**: pandas>=2.0.0, numpy>=1.24.0
* **Machine Learning**: scikit-learn>=1.3.0
* **Gradient Boosting**: xgboost>=2.0.0, lightgbm>=4.0.0, catboost>=1.2
* **Visualization**: matplotlib>=3.7.0, seaborn>=0.12.0
* **Configuration**: pyyaml>=6.0

Additional dependencies for specific features:

* **Feature Engineering**: category_encoders, lofo-importance
* **Imbalanced Learning**: imbalanced-learn
* **Calibration**: venn-abers

Platform-Specific Notes
-----------------------

**macOS (Apple Silicon)**
    If you're on an M1/M2 Mac, some packages may require special handling.
    LightGBM and XGBoost should install correctly with recent versions.
    
**Windows**
    The pinned Pillow source build requires a C compiler and the JPEG and
    zlib development libraries.

**Linux**
    On Ubuntu or Debian, install ``build-essential``, ``python3-dev``,
    ``libjpeg-dev`` and ``zlib1g-dev`` before installing AlphaPy.

Verifying Installation
----------------------

After installation, verify that AlphaPy Pro is correctly installed::

    # Check if the alphapy command is available
    alphapy --help

    # In Python, verify imports
    python -c "import alphapy; print(alphapy.__version__)"

Troubleshooting
---------------

If you encounter installation issues:

1. **Upgrade pip**: ``pip install --upgrade pip``
2. **Clear pip cache**: ``pip cache purge``
3. **Install with verbose output**: ``pip install -v -c constraints.txt -e .``
4. **Check for conflicting packages**: ``pip check``

For specific package issues, consult the documentation for that package:

* XGBoost: https://xgboost.readthedocs.io/
* LightGBM: https://lightgbm.readthedocs.io/
* CatBoost: https://catboost.ai/docs/
