# 协作开发指南

本仓库遵循课程《Python 与 GitHub 工程代码规范》，采用基于 `main` 主分支的短分支 + Pull Request 协作流程。

## 1. 分支命名约定

- `main`：始终保持稳定、可运行且 CI 全绿。
- `feature/<issue-id>-<short-desc>`：新增算法或功能模块。
- `fix/<issue-id>-<short-desc>`：缺陷修复。
- `docs/<short-desc>`：文档更新。
- `experiment/<short-desc>`：参数或鲁棒性实验。

## 2. 提交信息约定

采用简化 Conventional Commits：`type(scope): summary`，例如：

- `feat(models): add genetic algorithm solver`
- `test(core): add end-to-end smoke test`
- `docs(results): add experiment logs and summary plots`

## 3. 提交前本地检查

每次推送或发起 PR 前请确保以下命令全部通过：

```bash
ruff format .
ruff check .
pytest -q
```
