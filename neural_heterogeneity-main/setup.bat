@echo off
REM ============================================================
REM  Neural Heterogeneity SNN — One-click Windows Setup
REM  Run: setup.bat
REM ============================================================

echo.
echo === Neural Heterogeneity SNN Environment Setup ===
echo.

REM --- Check Python ---
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10+ from https://python.org
    echo         Check "Add Python to PATH" during installation.
    pause
    exit /b 1
)
python --version
echo.

REM --- Install PyTorch (CUDA 11.8 by default, or CPU if no GPU) ---
echo [1/3] Installing PyTorch...
nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    echo        GPU detected — installing CUDA 11.8 version
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
) else (
    echo        No GPU — installing CPU-only version
    pip install torch torchvision torchaudio
)

REM --- Install remaining dependencies ---
echo.
echo [2/3] Installing dependencies from requirements.txt...
pip install -r requirements.txt

REM --- Verify ---
echo.
echo [3/3] Verifying installation...
python -c "import torch; print('  PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import numpy; print('  NumPy:', numpy.__version__)"
python -c "import tables; print('  PyTables:', tables.__version__)"
python -c "import scipy; print('  SciPy:', scipy.__version__)"
python -c "import torchinfo; print('  torchinfo: OK')"
python -c "import matplotlib; print('  Matplotlib:', matplotlib.__version__)"

echo.
echo === Setup complete ===
echo.
echo To run an experiment:
echo   cd SuGD_code
echo   python main_full_hetero.py --dataset SHD
echo.
pause
