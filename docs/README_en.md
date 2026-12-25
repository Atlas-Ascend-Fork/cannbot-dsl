# CANNBot-DSL Documentation Directory

English | [简体中文](./README.md)

This directory contains the Chinese and English documentation and the documentation-site build resources:

```text
docs/
├── zh/                   # Chinese documentation
│   ├── README.md         # Documentation entry point
│   ├── api/              # API reference
│   │   ├── README.md     # API reference contents
│   │   └── figures/      # Shared API figures
│   ├── guide/            # Development guide and programming model
│   │   └── README.md     # Development guide contents
│   ├── build/            # Environment setup, installation, and sample execution
│   ├── release-notes/    # Release notes by version
│   └── release-notes.md  # Release notes index
├── en/                   # English documentation
│   ├── README.md         # Documentation entry point
│   ├── api/              # API reference
│   ├── guide/            # Development guide and programming model
│   ├── build/            # Environment setup, installation, and sample execution
│   ├── release-notes/    # Release notes by version
│   └── release-notes.md  # Release notes index
├── samples/              # Operator sample indexes
│   ├── index.md          # Chinese sample index
│   └── index_en.md       # English sample index
├── figures/              # Sample figures
├── project/              # Site build project and homepage sources
├── README.md             # Directory and build instructions in Chinese
└── README_en.md          # Directory and build instructions in English
```

## Build the Documentation Locally

The documentation site uses VitePress. Install Node.js 18 or later and enter the build directory:

```bash
cd docs/project
npm install
```

Start the development server. Pages reload when you edit Markdown files:

```bash
npm run dev
```

Open `http://localhost:5173/`. To check the production build, run:

```bash
npm run build
npm run preview
```

`npm run build` writes the static site to `docs/project/.vitepress/dist/`. `npm run preview` serves the output locally. Before submitting changes, verify that the build succeeds and page links work, and run:

```bash
git diff --check
```

Documentation content is in `docs/zh/` and `docs/en/`. VitePress configuration, theme, and build scripts are in `docs/project/`. The homepage sources are `docs/project/home.md` and `docs/project/home-en.md`, which build to `/` and `/en/`, respectively. The Chinese and English directory `README.md` files are repository indexes. Parent entries in the development guide use the corresponding directory's `README.md`. The site sidebar links to those pages.
