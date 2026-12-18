# Handoff formats

## Lifecycle

Use the same YAML `status` in the handoff and, when applicable, the vault
motivation. Keep the approved revision as the historical source. Only lifecycle
metadata changes in the copied frontmatter. Preserve the original body.

- Move `open` to `in-progress` once the spec links the handoff.
- For an explicit pause set `paused` and record a dated reason. Resume to
  `in-progress` without removing the history.
- At closeout set `closed` for a close disposition or `follow-up` for a
  follow-up disposition with a next question. The spec may be marked
  completed for the delivered scope in either case.

For standalone work, use the feature ID in place of a motivation ID, begin
with the research question after frontmatter and omit the vault steps.

## Vault to repo

Paste the complete approved motivation Markdown at the start of the feature's
`handoff.md`. Keep the motivation ID, sections, scripts, and expected results.
The source line belongs immediately after the YAML frontmatter, or above the
title if there is no frontmatter.

```markdown
> Source — vault path `Research/<project>/Motivations/Lxx - <short title>.md` · commit `<full vault commit ID>`
```

Use vault-relative paths for vault files, repo-relative paths for experiment
files, and stable URLs for external sources.

## Repo to vault

After convergence, append the dated conclusion, caveat, disposition and
supporting evidence to the feature's `handoff.md`. Reuse an existing return
for the same outcome. Return the closeout under the same vault ID. In the
returned copy, cite the handoff or report by its repo-relative path and full
experiment commit ID. For an uncommitted return, cite a saved snapshot and its
SHA-256. Use repo-relative paths or stable URLs for supporting runs and artifacts.

```markdown
# Return <vault ID> · <YYYY-MM-DD>

- Conclusion — <answer supported by the evidence, or inconclusive>
- Caveat — <main limit or open question>
- Disposition — <close | follow up, with the next question>
- Evidence — <repo-relative handoff or report path and full experiment commit ID, or saved snapshot and SHA-256> · <supporting run or artifact references>
```
