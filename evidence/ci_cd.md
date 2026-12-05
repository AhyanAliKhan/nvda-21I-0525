# CI/CD: GitHub Actions and GHCR (2026-12-05)

Workflow: `.github/workflows/ci.yml`. It runs on every push and pull request to `main`, and
on release tags `vX.Y.Z`. Authentication uses only the built-in `GITHUB_TOKEN`
(`packages: write`); no repository secrets are stored.

| Job | Steps |
|---|---|
| `tests (pytest)` | Install pinned dependencies → materialize the DVC dataset (md5-checked) → `pytest -v` (JUnit report uploaded as an artifact) → `docker compose config` validation |
| `build, smoke-test and publish image` | Buildx with the GHA layer cache → build and load → run the container offline and check `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status` and `make test` inside the image → log in to GHCR → push |

Pull requests build and test but do not publish.

## Runs

| Run | Commit | Result |
|---|---|---|
| [47496585411](https://github.com/AhyanAliKhan/nvda-21I-0525/actions/runs/47496585411) | `6adb860` ci: GitHub Actions … | success. 72 passed, 0 skipped (the real DVC dataset test ran). Image smoke test passed. Published `sha-6adb860` and `latest`. Warning: Node.js 20 actions are deprecated |
| [47497048995](https://github.com/AhyanAliKhan/nvda-21I-0525/actions/runs/47497048995) | `3a1be57` ci: move actions to their Node 24 majors | success. Both jobs green with no deprecation warnings. Published `sha-3a1be57` and `latest` |

## Published image

- Package (public): https://github.com/users/AhyanAliKhan/packages/container/package/nvda-21i-0525
- `docker pull ghcr.io/ahyanalikhan/nvda-21i-0525:sha-6adb860`
- Tags:
  - `sha-<short commit>`: immutable, one per commit on main;
  - `latest`: tip of main;
  - `X.Y.Z` and `X.Y`: from release tags.
- OCI labels link the image to the source revision
  (`org.opencontainers.image.revision`, `org.opencontainers.image.source`).
