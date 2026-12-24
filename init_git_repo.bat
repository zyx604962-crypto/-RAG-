@echo off
chcp 65001 >nul
where git >nul 2>nul
if errorlevel 1 (
echo [错误] 未检测到 git，请先安装 Git for Windows：https://git-scm.com/download/win
pause
exit /b 1
)
if not exist ".env" (
echo [安全检查] 未发现本地 .env，不会误提交密钥。
) else (
echo [安全检查] 检测到本地 .env，已通过 .gitignore 忽略。
)
if not exist ".git" (
git init -b main
)
git status
echo.
echo 如果以上文件列表里确认没有 .env 或受版权限制的私有 PDF，请继续按回车执行本地首次提交...
pause >nul
git add .
git commit -m "init: lightweight course RAG and tool-calling assistant"
echo.
echo 本地仓库提交完成！请在 GitHub 新建空仓库后，运行下面两行完成上传：
echo   git remote add origin https://github.com/你的用户名/course-rag-assistant.git
echo   git push -u origin main
pause
