// @ts-check
import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import react from "@astrojs/react";
import { unified } from "@astrojs/markdown-remark";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

// Set SHOWCASE_BASE (e.g. "/issue-triage") when deploying under a sub-path.
export default defineConfig({
  base: process.env.SHOWCASE_BASE ?? "/",
  trailingSlash: "always",
  integrations: [mdx(), react()],
  markdown: {
    processor: unified({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] }),
    shikiConfig: { themes: { light: "github-light", dark: "github-dark-dimmed" } },
  },
});
