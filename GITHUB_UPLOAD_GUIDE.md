# GitHub 上传指南

## 步骤 1: 添加文件到 Git

```bash
cd /home/chelili/桌面/video-SALMOMN-2
git add .
```

## 步骤 2: 创建初始提交

```bash
git commit -m "Initial commit: video-SALMONN-2 project"
```

## 步骤 3: 在 GitHub 上创建新仓库

1. 登录 GitHub (https://github.com)
2. 点击右上角的 "+" 号，选择 "New repository"
3. 填写仓库名称（例如：`video-SALMONN-2`）
4. 选择 Public 或 Private
5. **不要**勾选 "Initialize this repository with a README"（因为本地已有代码）
6. 点击 "Create repository"

## 步骤 4: 连接本地仓库到 GitHub

GitHub 创建仓库后会显示命令，类似这样：

```bash
git remote add origin https://github.com/你的用户名/video-SALMONN-2.git
git branch -M main
git push -u origin main
```

或者如果使用 SSH：

```bash
git remote add origin git@github.com:你的用户名/video-SALMONN-2.git
git branch -M main
git push -u origin main
```

## 注意事项

- `.gitignore` 文件已经创建，会自动排除大文件、checkpoint、data 等目录
- 如果遇到认证问题，可能需要配置 GitHub Personal Access Token
- 如果仓库很大，上传可能需要一些时间

