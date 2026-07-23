# PyCharm / Git 使用说明

## 本仓库已完成的步骤

- 已创建 `.gitignore`（排除 `.env`、`.venv`、大模型权重）
- 已创建 `README.md` 与 `docs/portfolio/`（按角色分册：`ayaka/`、`sandrone/`）
- 已执行 `git init` 和首次提交（若你在本地看到 `.git` 目录即成功）

## 你需要做的：推到 GitHub

### 1. 在 GitHub 创建空仓库

1. 打开 https://github.com/new
2. 仓库名例如：`aigc-tools`
3. 选 **Public**
4. **不要**勾选 README
5. 创建后记下地址：`https://github.com/你的用户名/aigc-tools.git`

### 2. 在 PyCharm 里 Push

1. **Git → Manage Remotes…**
2. 点 **+**，Name=`origin`，URL=你的 GitHub 地址
3. **Git → Push…**（或 Ctrl+Shift+K）
4. 首次登录 GitHub 授权

### 3. 日常更新

改代码 → 左侧 **Commit** → 写说明 → **Commit** → **Push**

## 命令行方式（可选）

```powershell
cd d:\workspace\python_pro\python_pro_project1
git remote add origin https://github.com/你的用户名/aigc-tools.git
git branch -M main
git push -u origin main
```

## 切勿提交

- `.env`（含 API Key）
- `*.safetensors` / 大模型
- `.venv/`
