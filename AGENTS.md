# 仓库 Release 维护

- 发布新版时，对照现有 Release 列出被替代的引擎、Provider、权重和 All-in-One。按组件、平台和精度分别保留最新可用版本。独立版本的权重、音色，以及现行 Provider 仍引用的附件，按实际依赖保留。
- 用通过 CI 的构建发布新版，并核对 GitHub 下载地址、SHA256 和所有目标平台。All-in-One 需要验证解压与安装入口。分卷的全部文件、分卷校验和整包校验应一起验证。发布或验证失败时保留上一套可用产物。
- 新版本验证完成后，在同一轮清理中删除被替代的 Release 或旧附件。旧 All-in-One 的所有分卷和配套 SHA256 一并删除。保留 Git 标签和源码历史，以便追溯已发布的构建。
- 保持 `umeko-provider` 为 GitHub Latest，因为 Provider 的固定下载链接使用 `/releases/latest/download/`。离线包集中在 `umeko-all-in-one-packages`。更新仍引用旧文件的 README、发布说明、打包工具和安装配置，再验证保留的下载入口和依赖文件。
