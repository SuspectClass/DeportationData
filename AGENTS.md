# Notebook report conventions

- Put each numbered report question's Markdown heading before that question's analysis cells. The heading serves as both a notebook navigation aid and the visible report section heading.
- Keep section-specific calculations below their numbered heading. Put shared setup and calculations in clearly labeled internal sections when they are used by multiple questions.
- Keep dynamic report prose in meaningfully named `markdown-template:` cells and display each block with its own code cell at the intended point in the report flow.
- Build and render each chart in its plotting cell with `figman.render(fig, "semantic_name")`. Keep figure names, visible titles, and report order stable unless the task calls for changing them.
