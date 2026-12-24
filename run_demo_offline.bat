@echo off
chcp 65001 >nul
if exist ".venv\Scripts\activate.bat" call .venv\Scripts\activate.bat
echo [1/2] 正在使用示例笔记运行单元测试 ...
python -m unittest discover -s tests -v
echo.
echo [2/2] 正在启动离线烟雾测试单句演示（可改用交互模式：python scripts/demo_cli.py --backend offline）...
python scripts/demo_cli.py --backend offline --docs-dir data/sample_docs --query "Python里浅拷贝和深拷贝有什么核心区别？"
pause
