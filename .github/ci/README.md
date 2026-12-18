# TARA CI runtime

The runtime is published at `ghcr.io/<owner>/<repository>-ci` from the default
branch. Run **Publish TARA CI runtime** manually for the first publication.
The first run pushes a candidate. If the package starts private, set its
visibility to **Public** in the package settings and rerun the publisher. It
requires an anonymous digest pull and a successful smoke test before it
advances `verified`. Enable required PR checks only after the first verified
image has been published and used by a PR.

The publisher runs on the first of each month at 04:17 UTC and can also be
dispatched manually. For an urgent dependency change, merge the relevant
runtime files to the default branch and dispatch the publisher. Changes to
`pyproject.toml` that need new third-party dependencies require publishing a
new runtime before checks can use those dependencies.

PR checks resolve `verified` once and use that digest for pytest and both
notebook jobs. The workflow summary records the digest. The image contains
dependencies only. TARA imports come from the PR checkout. Each fresh runner
still pulls the image.
