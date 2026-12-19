# Showcase site

A static site that explains the project end to end (Phases 0–3): architecture, every phase's design, formulas, charts, code walkthroughs, negative results and interview prep. Built with Astro + MDX + React islands; charts are custom SVG; formulas are KaTeX; search is Pagefind.

## Run it

```bash
cd showcase
npm install
npm run dev        # http://localhost:4321 (search works only after a build)
npm run build      # static site in dist/, plus the Pagefind search index
npm run preview    # serve dist/
```

To deploy under a sub-path (for example GitHub Pages at `/issue-triage/`), build with `SHOWCASE_BASE=/issue-triage npm run build`. Internal links written in MDX as `/page/` assume the site is served at the root.

## Where the content comes from

- **Numbers**: copied from `docs/results.md` and `docs/decisions.md`. `uv run python scripts/showcase/check_numbers.py` (from the repo root) fails if a page has a number that is not in the record.
- **Charts**: `src/data/generated/*.json`, aggregate reports copied from the private `data/interim/` layer by `uv run python scripts/showcase/export_aggregates.py`. The exporter refuses files that contain personal-data keys, e-mails, @mentions or long free text, and `tests/test_showcase_data.py` checks the committed files.
- **Code excerpts**: read from `src/` at build time by `CodeExcerpt` (by function name), so they never drift from the repo.
- **Decision log and results ledger**: rendered from the markdown files at build time.

No raw issue text, titles, usernames or e-mails appear on the site. The example issue on the home page is made up.

## Layout

```
src/pages/        one file per chapter (MDX), plus decisions/results ledgers
src/components/   Callout, Verdict (stamps), RuleCard, Stat, Source, CodeExcerpt, Ledger
src/components/charts/    Bars, Forest (paired intervals), Lines, Columns, Heatmap
src/components/diagrams/  architecture, flows, and per-phase SVG diagrams
src/data/         nav, pre-registered rules, generated aggregates
src/styles/global.css     design tokens (light/dark), typography, chart styles
```
