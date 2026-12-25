
# CANNBot-DSL 文档目录

简体中文 | [English](./README_en.md)

本目录保存 CANNBot-DSL 的中文、英文文档和文档站构建资源：

```text
docs/
├── zh/                   # 中文文档
│   ├── README.md         # 文档入口
│   ├── api/              # API参考
│   │   ├── README.md     # API手册目录
│   │   └── figures/      # API公共图片
│   ├── guide/            # 开发指南与编程模型
│   │   └── README.md     # 开发指南目录
│   ├── build/            # 环境部署、编译安装和样例运行
│   ├── release-notes/    # 各版本说明
│   └── release-notes.md  # 版本说明入口
├── en/                   # 英文文档
│   ├── README.md         # 文档入口
│   ├── api/              # API参考
│   ├── guide/            # 开发指南与编程模型
│   ├── build/            # 环境部署、编译安装和样例运行
│   ├── release-notes/    # 各版本说明
│   └── release-notes.md  # 版本说明入口
├── samples/              # 算子样例索引
│   ├── index.md          # 中文样例索引
│   └── index_en.md       # 英文样例索引
├── figures/              # 样例相关图片
├── project/              # 文档站构建工程和首页源文件
├── README.md             # 中文目录说明和构建方法
└── README_en.md          # 英文目录说明和构建方法
```

[docs/en](./en/)目录中的英文文档由专业团队根据[docs/zh](./zh/)目录翻译和审校后发布，受翻译与发布周期影响，可能滞后于中文版本。如中英文版本存在差异，请以中文版本为准。
## 文档本地构建

文档站使用 VitePress 构建，构建工程位于 `docs/project/`。本地构建前请安装 Node.js 18 或更高版本，并进入构建工程目录：

```bash
cd docs/project
npm install
```

启动开发服务器，修改 Markdown 后页面会自动刷新：

```bash
npm run dev
```

默认访问 `http://localhost:5173/`。如果只需要检查正式构建结果，请执行：

```bash
npm run build
npm run preview
```

`npm run build` 会生成 `docs/project/.vitepress/dist/` 静态站点；`npm run preview` 用于预览该构建产物。提交文档前请检查构建是否成功、页面链接是否可访问，并执行：

```bash
git diff --check
```

文档正文位于 `docs/zh/` 和 `docs/en/`，VitePress 配置、主题和构建脚本位于 `docs/project/`。网站首页源文件为 `docs/project/home.md` 和 `docs/project/home-en.md`，分别构建到 `/` 和 `/en/`；中文、英文目录中的 `README.md` 用于仓库内阅读，不作为站点页面构建。开发指南的父节点使用对应目录下的 `README.md`，文档站侧边栏链接到这些页面。
