# ResAge contributor instructions

## Development

- Fetch the latest branches and check `git status` before editing. Work on `dev` and preserve any unrelated local changes.
- Keep each commit focused on one change. Commit frequently with a short, descriptive message.
- Keep API keys, local environment files, and research checkpoints out of Git. Use mocked providers in automated tests.

## Verification

Use Python 3.12 and run the same checks as GitHub Actions from the repository root.

```bash
uv sync --locked --python 3.12
uv run --no-sync python -m unittest discover -v
uv run --no-sync python main.py --help
uv run --no-sync python main.py --version
```

Review the staged diff and run `git diff --cached --check` before committing.

## Pull requests

1. Push the verified commits to `dev`. Route changes to `main` through a pull request. Never push directly to `main`.
2. Review `git diff origin/main...dev` and check for an existing open PR from `dev` to `main`. Update it if one exists, otherwise open a new PR.
3. Use a concise, action-oriented title that names the change. Follow it with a short description explaining what changed, why, and which checks passed.
4. Monitor GitHub Actions. Fix failures on `dev` and push the corrections to the same PR.
5. When the user requests a merge, wait for required checks and approvals, merge through GitHub, and verify the result on `main`. Otherwise, share the open PR link and check status.
