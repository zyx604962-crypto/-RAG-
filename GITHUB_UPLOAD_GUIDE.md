# 本地部署、上传 GitHub 与课堂展示指南

## 第一步：解压到本地英文路径

建议将本文件夹放在不含中文空格的路径下，例如：
`D:\Projects\course-rag-assistant`

## 第二步：初始化环境并跑一次自检

1. 双击 `setup_windows.bat` 创建 `.venv` 并安装依赖（需联网安装一次）。
2. 双击 `run_demo_offline.bat`，确认单元测试全部通过，并看到带 `[片段1]` 标注的示例回答。

## 第三步：上传到你自己的 GitHub 仓库

1. 打开 GitHub，点击右上角 `+` -> `New repository`。
2. 仓库名建议：`course-rag-assistant`；可见性按需选 Public 或 Private；**不要**勾选 `Add a README file`（仓库里已经写好了）。
3. 在本地项目根目录双击 `init_git_repo.bat`（或手工打开终端执行）：
```bash
git init -b main
git status          # 重点核对：不能出现 .env，也不能出现未授权的私有课程 PDF！
git add .
git commit -m "init: lightweight course RAG and tool-calling assistant"
git remote add origin https://github.com/你的用户名/course-rag-assistant.git
git push -u origin main

```


> 首次 `git push` 时 Git for Windows 会弹出浏览器登录框（或让你填 Personal Access Token），按提示授权即可。



## 第四步：老师问起项目时的 3 分钟演示路线

1. **打开 GitHub 页面**展示 `README.md` 与清晰的 `src/`、`scripts/`、`tests/` 目录分层。
2. **终端现场跑 4 个命令**：
* 单元测试与安全边界：`python -m unittest discover -s tests -v`（可顺口介绍拦截 `../` 路径穿越与 `top_k` 越界校验）。
* 正常课程问答：`python scripts/demo_cli.py --backend offline --docs-dir data/sample_docs --query "Python里浅拷贝和深拷贝有什么核心区别？"`（展示混合检索得分与 `[片段1]` 引用标签）。
* 精确查找工具路由：`python scripts/demo_cli.py --backend offline --docs-dir data/sample_docs --query "请精确查找 strcmp 函数的用法和返回值说明。"`（展示自动切到 `lookup_exact_term`）。
* 超纲拒答拦截：`python scripts/demo_cli.py --backend offline --docs-dir data/sample_docs --query "明天哈尔滨气温多少？"`（展示未过相似度阈值时直接跳过生成并输出标准拒答句）。


3. **老师常见追问速答**：
* *“为什么没用 LangChain？”* -> 课程轻量场景需要完全掌控分块元数据、阈值拦截、工具白名单与日志字段；当前 8 个 `src/` 核心模块共 1,579 行（含空行和注释），每条逻辑都能直接对应实验设计，方便复现和排查。
* *“示例数据和论文真实实验怎么区分？”* -> `sample_docs/` 只用于流程演示与离线烟雾测试，真实数据把课程 PDF 放进 `data/docs/` 并配置 `.env` 重跑后才会产出，并且 `.gitignore` 默认保护私有讲义和 API 密钥。
* *“为什么不把拒答阈值固定写死 0.5？”* -> 不同向量模型（如 TF-IDF vs BGE vs API Embedding）余弦分布量纲差异很大，因此单独写了 `scripts/calibrate_threshold.py` 先看开发集正负样本分布再定档。
