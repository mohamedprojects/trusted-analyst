# Deploy runbook: Docker Compose on a small VM

Default target (`CHANGE ME` in the brief). One VM runs the whole stack: Postgres, Langfuse
(plus its ClickHouse, Redis, MinIO and Postgres), the API and the UI. Sizing: 4 vCPU / 8 GB RAM /
40 GB disk (ClickHouse is the hungry one). These steps are the whole
procedure.

## 1. Prepare the VM (once)

```bash
# Ubuntu 24.04 example
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"   # log out and back in
git clone <repo-url> trusted-analyst && cd trusted-analyst
```

Open only 22 (SSH) and 443/80 (reverse proxy) to the internet. The compose file publishes every
port on `127.0.0.1` only (Postgres 5433, Langfuse 3000, api 8000, ui 8501). Keep it that way: ports
that Docker publishes on `0.0.0.0` bypass `ufw` and the host firewall rules, so a firewall alone does
not protect them. Expose the UI only through a reverse proxy (Caddy or nginx on the same host, proxying
to `127.0.0.1:8501`) with TLS and basic auth or SSO, and reach Langfuse through an SSH tunnel or the
same kind of proxy. The api and ui containers receive an explicit list of variables, not your whole
`.env`; admin database credentials stay out of them.

The nightly eval is opt-in: set the repo variable `NIGHTLY_EVAL=true` to enable the schedule. It needs
the secrets `ANTHROPIC_API_KEY`, `KAGGLE_USERNAME` and `KAGGLE_KEY`, and skips itself without them.

## 2. Configure secrets (never commit them)

```bash
cp .env.example .env
chmod 600 .env
```

Edit `.env`. Generate real values, do not keep the local-dev defaults:

| Variable | How |
|---|---|
| `POSTGRES_PASSWORD`, `ANALYST_RO_PASSWORD` | `openssl rand -base64 24` |
| `LANGFUSE_SALT`, `LANGFUSE_NEXTAUTH_SECRET` | `openssl rand -base64 32` |
| `LANGFUSE_ENCRYPTION_KEY` | `openssl rand -hex 32` (64 hex chars) |
| `LANGFUSE_DB_PASSWORD`, `LANGFUSE_CLICKHOUSE_PASSWORD`, `LANGFUSE_REDIS_PASSWORD`, `LANGFUSE_MINIO_PASSWORD` | `openssl rand -base64 24` |
| `LANGFUSE_INIT_USER_EMAIL`, `LANGFUSE_INIT_USER_PASSWORD` | the admin login for the Langfuse UI |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | choose any `pk-lf-...` / `sk-lf-...` strings; Langfuse creates the project with exactly these keys on first start |
| `LANGFUSE_HOST` | the URL users reach Langfuse on (it is also `NEXTAUTH_URL`) |
| `LLM_PROVIDER`, `ANTHROPIC_API_KEY` | `anthropic` plus your key; keep `fake` for a keyless demo |

Changing `POSTGRES_PASSWORD` or the Langfuse infra passwords after the first start does not
change the stored volumes; wipe the volume (or `ALTER ROLE`) if you must rotate.

## 3. Start

```bash
docker compose --profile observability --profile app up -d --build --wait
docker compose --profile observability --profile app ps
```

Langfuse first-run takes 1 to 2 minutes (database and ClickHouse migrations). Health:

```bash
curl -fsS http://localhost:3000/api/public/health   # {"status":"OK",...}
curl -fsS http://localhost:8000/health               # "database":"ok"; "degraded" = API up, warehouse down
```

## 4. Load the data (once, and after dbt changes)

```bash
uv sync --all-extras
make data && make dbt
```

(or run the same commands in a one-off container on the compose network).

## 5. Verify

1. Open the UI, ask a question.
2. In Langfuse (Traces) the question appears as a trace with nested llm/tool/sql spans, tokens,
   cost and `prompt_version`.

## Operations

| Task | Command |
|---|---|
| Logs | `docker compose --profile observability --profile app logs -f --tail=100 api` |
| Update | `git pull && docker compose --profile observability --profile app up -d --build` |
| Stop (keep data) | `docker compose --profile observability --profile app down` |
| Back up warehouse | `docker compose exec -T postgres pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB" \| gzip > backup-$(date +%F).sql.gz` |
| Back up Langfuse | the named volumes `langfuse_db`, `langfuse_clickhouse_data`, `langfuse_minio_data` (stop the stack, tar them) |
| Wipe everything | `docker compose --profile observability --profile app down -v` (destroys data) |

## Rollback

`git checkout <previous-tag> && docker compose --profile observability --profile app up -d --build`.
Data volumes are untouched by an image rebuild. Restore the warehouse from the last `pg_dump` if a
dbt change corrupted marts (`make dbt` is idempotent and rebuilds them from `raw`).

## Local development differences

`make up` starts only Postgres and Langfuse (no `app` profile); api and ui run from the host with
`make api` and `make ui`. Langfuse version is pinned with `LANGFUSE_VERSION` (default major `4`;
it needs ClickHouse 26.x, which the compose file pins).

## Alternatives

Fly.io or Render work with the same `docker/app.Dockerfile` (api and ui are two services running
different commands); Langfuse would then be Langfuse Cloud (`LANGFUSE_HOST=https://cloud.langfuse.com`
with that project's keys) instead of self-hosted.
