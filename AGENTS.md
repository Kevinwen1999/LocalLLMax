## Agent skills

### Issue tracker

Issues live in GitHub Issues for Kevinwen1999/LocalLLMax, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

Work each ticket on its own branch off `origin/main`, named `<slug>-<issue>` (e.g. `empty-answer-52`), created before the first commit. When two tickets in one request change the same code, branch the second off the first and open its PR against it; GitHub retargets it to `main` once the first merges.

### Triage labels

The five default labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
