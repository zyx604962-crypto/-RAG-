@echo off
chcp 65001 >nul
echo [1/3] 正在创建 Python 虚拟环境 .venv ...
python --version >nul 2>&1
if errorlevel 1 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if errorlevel 1 (
    echo [错误] 未检测到可用的 python 命令，请先安装 Python 3.10+ 并勾选 Add to PATH。
    pause
    exit /b 1
)
echo [2/3] 正在激活虚拟环境并安装 requirements.txt ...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo [3/3] 环境准备完成！
echo 提示：
echo   - 无网演示可双击 run_demo_offline.bat
echo   - 若需接入大模型 API，请复制 .env.example 为 .env 并填入自己的 API Key
pause
