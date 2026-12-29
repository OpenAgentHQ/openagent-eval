# Changelog entries

Each pull request adds one small file here instead of editing `CHANGELOG.md`, so pull requests don't conflict with each other. The files are merged into `CHANGELOG.md` at release.

## Add an entry

Create `changelog.d/<short-name>.<type>.md`. Pick any short name that isn't taken, such as the issue number or a few words about the change.

For example, `changelog.d/fix-gemini-ids.fixed.md`:

```markdown
`oaeval init` writes current Gemini model IDs. (#123) (@your-username)
```

- Write one entry per file, and end it with the GitHub username of the pull request author. CI fails without it.
- If your pull request needs more than one entry, add more files.

## Types

| Type | Use it for |
|------|------------|
| `breaking` | Changes that need users to update their code or config |
| `added` | New features |
| `changed` | Changes to existing behavior |
| `deprecated` | Features that will be removed |
| `removed` | Features that were removed |
| `fixed` | Bug fixes |
| `security` | Security fixes |

## Preview

```bash
uvx towncrier==26.9.0 build --draft --version preview
```
