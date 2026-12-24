# Select and preserve visual style

Read this before choosing a style preset. [The style catalog](style-catalog.md) holds every ID and the composition rules.

Use `python scripts/hatch.py styles` to enumerate the versioned visual library, `styles --search WORD` or `--category ID` to narrow it, and `style --style-preset ID` to inspect the full artistic direction and limitations. Add `--json` for agent-readable metadata. Read [the style catalog](style-catalog.md) for every ID, category quick starts, composition rules and contributor instructions; do not load the entire catalog into a generation prompt.

Select a stable ID or declared alias with the existing `--style-preset`. Add explicit refinements with `--style-notes` and zero to four separate themes with repeated `--style-modifier`; enumerate those with `style-modifiers`. Keep themes, treatments and aliases separate from the technique count. Preserve the original nine presets and existing profile semantics.

Resolve the style once during preparation. Keep `pet_request.json.resolved_style`, its version/hash and exact contract unchanged across canonical-base generation, rows, retries, repair, resume and archive restoration. Every profile receives the complete selected instructions. Explicit requirements/avoidances, approved references/identity and the profile contract take precedence. For an imported base, preserve its approved existing rendering; do not restyle it or label it generated because a preset was requested. For reference-guided `auto`, lock the exact rendering through canonical visual review.

Read compatibility warnings before generation. Adapt glass, light effects, fibers, fine marks and decorative techniques into a readable isolated silhouette. Resolve unsupported chroma combinations using alpha or a deliberate supported adaptation before proceeding. New runs use the style's recommended extraction fallback; explicit profile filters win. Use nearest for crisp grids and filtered edges for continuous media, preserving fixed geometry. Review actual-size consistency and edge quality; record notes for every current warning. Automated catalog tests do not establish subjective imagegen artwork quality.
