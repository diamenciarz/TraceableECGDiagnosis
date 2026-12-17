# Extract shared functions

When the same job exists in more than one place, make **one function** and call it from each site. Search first, extract second, then delete the leftover copies.

This is how to simplify after two features have grown the same helper: OpenRouter `usage.cost` in extraction and knowledge-base building, token-count formatting on two run panels, a jsonl append used by both cost logs.

## Find the twin

Look for the same job, not the same filename:

- Matching helper names (`provider_usd`, `_as_float`, `formatTokenCount`).
- The same comment or docstring on two modules.
- The same formula or merge order (token fields, then `usage.cost`).
- UI that prints the same quantity the same way in two windows.

A domain wrapper around that job can stay at the call site (knowledge-base category totals, extractor phase labels). The shared function is the part both would have to change together.

## Extract once, call many

1. Put the function in a module **both callers already import** (`ecgpipeline/` for Python used by literature and graph building; `apps/viewer/src/utils/` for two overlay windows). A new file is warranted when several functions share that job. A four-line helper is enough if it encodes a rule.
2. Point every caller at that function. Keep call-site types and extra fields local.
3. Delete the duplicate bodies. Delete routes, dialogs, tests, and env-writing helpers that existed only to serve the old copy.

After this, a behavior change (treat list-price rows as not a charge; `$0` from the provider is a real charge) is one edit.

## Where it lives

Choose a home that keeps dependency direction: shared kernel (`ecgpipeline`) for Python used by two packages; viewer `utils` for two React surfaces. Literature does not import `graph_building` to reuse a helper, and the reverse is the same constraint.

## When to do this

Do it when you are already touching one of the copies, or when the user asks to reuse and drop unused code. Two live callers are enough. Coincidence of similar names with different jobs is left alone.
