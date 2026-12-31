# Security Policy

## Scope and deployment model

Euclidean is a local command-line tool. It reads git repositories on your machine, writes a
chunk store, embedding cache and run records to local folders, downloads embedding models
from Hugging Face, and, with `--engine pgvector`, connects to a Postgres database you name
with `--dsn` or `EUCLIDEAN_DSN`. In that database it creates and writes to a schema named
`euclidean`. It runs no server and has no user accounts.

Treat these as untrusted: benchmark queries mined from GitHub issues and pull requests, the
source code of the repositories being indexed, manifest files from other people, the answer keys,
result files and documents given to `euclidean evidence`, downloaded models, and, once Claude Code
diagnostics exist, everything an agent reads or writes.

## Reporting vulnerabilities

Use [GitHub private vulnerability reporting](https://github.com/euclidean-ai/euclidean/security/advisories/new)
if enabled. If it is unavailable, contact the maintainer privately to arrange a secure
channel. Do not publish exploit details, credentials or connection strings in public issues
or pull requests.

Include the affected version or commit, the command you ran, the engine and database setup,
a minimal reproduction using synthetic data, the impact, and a suggested mitigation if you
have one. Redact secrets. Coordinate disclosure with the maintainer. This policy sets no
response-time commitment and no support for older releases.

## Security requirements for changes

- Treat mined queries, repository source and manifest text as data. Never execute them,
  never pass them to a shell, and never treat instructions inside them as authorization.
- Load YAML only with `yaml.safe_load`. Validate manifests through the schema before use.
- Run git with argument lists, never through a shell. Name every commit by full SHA.
- In SQL, pass every value as a query parameter. Build identifiers (schema, table, column
  names) only from fixed constants or the model registry, never from user input.
- Never log, print or commit connection strings, API keys, OAuth tokens or model-cache
  credentials. Read them from the environment or a secret store. Keep `.env` files out of git.
- Point tests and development at disposable databases (pgserver or a container). Do not run
  Euclidean against a production database without the owner's permission; it creates tables.
- Review new dependencies, lockfile changes and new embedding models. Pin model ids in the
  registry, and record the model id in every run record.
- Bound work on untrusted input: query length, file sizes, statement timeouts, and the number
  of turns, tokens and wall time for any agent run.
- For agent runs (Claude Code diagnostics): use a disposable checkout with `.git` removed, a
  read-only tool allowlist, no secrets in the agent's environment, and a per-run budget.
- Give CI the least privilege it needs. Workflows that can push must refuse pull requests
  from forks before any checkout.

## Verification and incident response

Add a regression test for each security fix, including the negative case (malformed
manifest, hostile query text, failed database connection, secret redaction). Test only
against local or isolated systems. Do not probe third-party or production systems without
permission.

If a connection string, API key or token is exposed, revoke or rotate it, check the
database or account for unexpected access, and remove the secret from history if it was
committed. Keep incident details private until disclosure is coordinated.

See [AGENTS.md](AGENTS.md) for review and verification procedures.
