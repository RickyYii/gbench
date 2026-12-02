# Deploying `gbench-web` on Cloud Run

`gbench-web` supports containerized deployment on Google Cloud Run (or any HTTPS reverse-proxy environment) in two authentication modes:

1. **Vanilla hosted token mode (built-in, no plugin required)**: Run the base `deploy/Dockerfile` image directly using `GBENCH_WEB_AUTH_TOKEN` and `GBENCH_WEB_ALLOWED_HOSTS` for single-container viewer or remote-endpoint deployments (`--gcs-bucket`, `--remote-endpoint`).
2. **Plugin-extended mode (`GBENCH_WEB_PLUGIN`)**: Supply multi-user external SSO or IAP authentication, quota and deduplication policies, shared external state stores, remote job executors, log streams, artifact stores, and compute profiles.

[Back to the README](../README.md) | [gBench Web UI](web-ui.md)

## Security and Bind Model

By default, `gbench-web` runs in `local_token` mode and **refuses** to bind to non-loopback addresses (`0.0.0.0`) or accept non-loopback `Host` headers. To bind `0.0.0.0` (as required inside Cloud Run containers listening on `$PORT`), choose one of the two paths below.

### Path 1: Vanilla Hosted Token Mode (No Plugin)

Configure all of the following when running `gbench-web` in a container:

- `GBENCH_WEB_AUTH_TOKEN`: Static bearer/bootstrap token with at least 32 characters and no whitespace or control characters. Store it in Secret Manager (`--set-secrets`) and pass it only via environment variable (there is no `--auth-token` CLI flag, and startup logs never print `GBENCH_WEB_AUTH_TOKEN`).
- `GBENCH_WEB_ALLOWED_HOSTS`: Comma-separated list of trusted `Host` header hostnames, IP literals, or multi-label wildcard suffixes (for example `*.run.app` or `my-svc-123.a.run.app`). Bare `*`, single-label wildcards (`*.com`, `*.app`), ports, paths, and `@` are rejected.
- `GBENCH_WEB_TLS_ENABLED=true`: Enforces `__Host-` `Secure; HttpOnly; SameSite=Strict` session cookies and HSTS headers behind Cloud Run HTTPS termination.
- `GBENCH_WEB_ALLOWED_ORIGINS` (optional): Comma-separated `http://` or `https://` origins allowed for CORS and cross-origin `Origin` checks (bare `*` and origins with paths, queries, or credentials are rejected). Same-origin `https://<Host>` requests are allowed automatically when `GBENCH_WEB_TLS_ENABLED=true` or `X-Forwarded-Proto: https` is set.
- `--max-instances=1`: Built-in `local_token` mode stores jobs in local SQLite and sessions in container memory, so keep the Cloud Run service pinned to one instance.
- `--no-allow-unauthenticated` (or Cloud Run IAP in front): Require IAM or IAP at the Cloud Run ingress in addition to `GBENCH_WEB_AUTH_TOKEN`.

### Path 2: Plugin-Extended Mode (`GBENCH_WEB_PLUGIN`)

For multi-instance scaling, multi-user SSO or IAP identity, shared external state stores, quotas, or remote executors, build a derived image with a registered `gbench.web.plugins` plugin whose `AuthProvider` sets:

- `mode = "external"`
- `requires_loopback_bind = False`
- `allowed_hosts()` returning the trusted service hostname(s) or wildcard suffix (for example `["*.run.app"]`)
- `allowed_origins()` returning allowed CORS origins

When external authentication is active:

- `GET /api/capabilities` returns `{api_version, auth_mode, principal, quota, compute_profiles, features}` so the UI skips the local bootstrap token gate.
- Rate limiting keys on the authenticated `principal.id` rather than proxy IP addresses.
- `GET /api/jobs/{job_id}/logs` emits `id: <cursor>` SSE frames and honors `Last-Event-ID` or `?last_event_id=` so the browser UI resumes from the last cursor across Cloud Run's 60-minute HTTP request timeout.

## Prerequisites and Required Deployer IAM Roles

Install `gcloud`, `docker` (with BuildKit), `openssl`, and `curl` on your workstation. The operator running the deployment commands needs the following IAM roles on the target GCP project:

| Deployer Role | Purpose |
| :--- | :--- |
| `roles/artifactregistry.admin` | Create Docker repositories and push images (or repository creator + writer). |
| `roles/iam.serviceAccountAdmin` | Create and delete the dedicated runtime service account. |
| `roles/iam.serviceAccountUser` | Act as the runtime service account (`iam.serviceAccounts.actAs`) when deploying `--service-account="$SA_EMAIL"`. |
| `roles/run.admin` | Deploy, inspect, and delete Cloud Run services. |
| `roles/serviceusage.serviceUsageAdmin` | Enable required GCP APIs via `gcloud services enable`. |
| `roles/storage.admin` | Create the private GCS bucket and manage bucket IAM bindings. |
| `roles/secretmanager.admin` | Create secrets, add versions, and bind per-secret access. |
| `roles/iap.admin` | Manage IAP policies (only required when enabling native Cloud Run IAP). |

Note on Secret Manager permissions: basic `roles/writer` (Editor) can create secrets and add versions, not call per-secret `gcloud secrets add-iam-policy-binding` (`secretmanager.secrets.setIamPolicy`) or read secret versions (`secretmanager.versions.access`). Grant `roles/secretmanager.admin` to the deployer rather than project-wide `roles/secretmanager.secretAccessor` on the runtime service account, so secret access stays scoped to the single secret.

## Configuration Variables (`.env`)

Copy [deploy/.env.example](../deploy/.env.example) to `deploy/.env`, fill in your GCP project and resource names, and load the variables into your shell before running the commands below. `deploy/.env` is excluded by both `.gitignore` and [Dockerfile.dockerignore](../deploy/Dockerfile.dockerignore), and `GBENCH_WEB_AUTH_TOKEN` should never be stored in `.env` for production.

```bash
cp deploy/.env.example deploy/.env
# Edit deploy/.env with your project, bucket, and service values.

set -a
source deploy/.env
set +a

export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:${IMAGE_TAG}"
```

Fish shell users can set the same values with `set -gx KEY value` (for example `set -gx PROJECT_ID your-gcp-project-id`).

With `PROJECT_ID` loaded, enable the required GCP APIs (`iap.googleapis.com` is needed only if you enable native Cloud Run IAP):

```bash
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  storage.googleapis.com \
  iam.googleapis.com \
  iap.googleapis.com \
  --project="$PROJECT_ID"
```

## Building and Deploying the Container

The multi-stage [Dockerfile](../deploy/Dockerfile) builds the React UI with Node 22 and installs `.[web]` plus `transformers` (without `torch` or `vllm`) into a non-root `python:3.12-slim` image so `--remote-endpoint` `--tokenizer` prompt sizing and chat-template checks work inside the container. Docker BuildKit applies [Dockerfile.dockerignore](../deploy/Dockerfile.dockerignore) to exclude local `.env*`, databases, `results/`, `tests/`, `web/node_modules/`, and Terraform state.

The container sets `GBENCH_WEB_REMOTE_ONLY=true` by default so 0-GPU Cloud Run instances open the composer in `Remote Endpoint` mode, display `Remote-only mode` in the header instead of `0/0 GPUs idle`, and reject local vLLM submissions (`POST /api/jobs`, `POST /api/jobs/{job_id}/clone`, and `POST /api/jobs/preflight` without `remote_endpoint`) with HTTP `422`. Override `-e GBENCH_WEB_REMOTE_ONLY=false` only when running on a GPU host with `vllm` installed or with a managed-compute plugin.

Configure Cloud Run HTTP startup and liveness probes against `GET /api/health`.

### End-to-End Vanilla Cloud Run Deployment

#### 1. Build and Push Image to Artifact Registry

Skip `gcloud artifacts repositories create` if the repository already exists.

```bash
gcloud artifacts repositories create "$AR_REPO" \
  --project="$PROJECT_ID" \
  --location="$REGION" \
  --repository-format=docker \
  --description="gbench-web container images"

gcloud auth configure-docker "${REGION}-docker.pkg.dev"

docker build -f deploy/Dockerfile -t "$IMAGE_URI" .
docker push "$IMAGE_URI"
```

#### 2. Create Least-Privilege Runtime Service Account and Private GCS Bucket

Skip `gcloud storage buckets create` if `gs://${GCS_BUCKET}` already exists.

```bash
gcloud iam service-accounts create "$SA_NAME" \
  --project="$PROJECT_ID" \
  --display-name="gbench-web Cloud Run runtime"

gcloud storage buckets create "gs://${GCS_BUCKET}" \
  --project="$PROJECT_ID" \
  --location="$REGION" \
  --uniform-bucket-level-access \
  --public-access-prevention

gcloud storage buckets add-iam-policy-binding "gs://${GCS_BUCKET}" \
  --project="$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin"
```

#### 3. Create Secret Manager Token and Grant Per-Secret Access

The `openssl` pipeline below generates a 48-character URL-safe token with no trailing newline and sends it directly to Secret Manager without writing it to disk.

```bash
gcloud secrets create "$SECRET_NAME" \
  --project="$PROJECT_ID" \
  --replication-policy="automatic"

openssl rand -base64 36 | tr '+/' '-_' | tr -d '=\n' | \
  gcloud secrets versions add "$SECRET_NAME" \
    --project="$PROJECT_ID" \
    --data-file=-

gcloud secrets add-iam-policy-binding "$SECRET_NAME" \
  --project="$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor"
```

#### 4. Deploy to Cloud Run

Deploy the standard IAM-authenticated service:

```bash
gcloud run deploy "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --image="$IMAGE_URI" \
  --service-account="$SA_EMAIL" \
  --no-allow-unauthenticated \
  --port=8080 \
  --cpu=1 \
  --memory=1Gi \
  --max-instances=1 \
  --session-affinity \
  --set-env-vars="GBENCH_WEB_ALLOWED_HOSTS=*.run.app,GBENCH_WEB_TLS_ENABLED=true,GBENCH_GCS_BUCKET=${GCS_BUCKET},GBENCH_GCS_PREFIX=${GCS_PREFIX}" \
  --set-secrets="GBENCH_WEB_AUTH_TOKEN=${SECRET_NAME}:latest"
```

After the first deploy, tighten `GBENCH_WEB_ALLOWED_HOSTS` to your exact service hostname (for example `gbench-web-12345.us-central1.run.app`) if wildcard subdomain matching is not needed. Set `GBENCH_WEB_ALLOWED_ORIGINS=https://your-origin.example` only if a separate frontend origin makes CORS calls. To pass multiple comma-separated hosts or origins inside `--set-env-vars`, use `gcloud`'s alternate delimiter syntax (for example `--set-env-vars="^@^GBENCH_WEB_ALLOWED_HOSTS=svc-a.run.app,svc-b.run.app@GBENCH_WEB_TLS_ENABLED=true@GBENCH_GCS_BUCKET=${GCS_BUCKET}@GBENCH_GCS_PREFIX=${GCS_PREFIX}"`).

**Optional: Native Cloud Run IAP for Browser Access**

If users will open the UI directly in a browser behind Google Identity-Aware Proxy, uncomment `IAP_MEMBER` in `deploy/.env` (or export it in your shell), deploy with `--iap`, and bind `roles/iap.httpsResourceAccessor`. Projects without a Google Cloud organization require initial IAP/OAuth setup in the Cloud Console before enabling `--iap`, and IAP IAM propagation can take about 30 to 60 seconds on a new service.

```bash
gcloud beta run deploy "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --image="$IMAGE_URI" \
  --service-account="$SA_EMAIL" \
  --no-allow-unauthenticated \
  --iap \
  --port=8080 \
  --cpu=1 \
  --memory=1Gi \
  --max-instances=1 \
  --session-affinity \
  --set-env-vars="GBENCH_WEB_ALLOWED_HOSTS=*.run.app,GBENCH_WEB_TLS_ENABLED=true,GBENCH_GCS_BUCKET=${GCS_BUCKET},GBENCH_GCS_PREFIX=${GCS_PREFIX}" \
  --set-secrets="GBENCH_WEB_AUTH_TOKEN=${SECRET_NAME}:latest"

gcloud beta iap web add-iam-policy-binding \
  --project="$PROJECT_ID" \
  --resource-type=cloud-run \
  --region="$REGION" \
  --service="$SERVICE_NAME" \
  --member="$IAP_MEMBER" \
  --role="roles/iap.httpsResourceAccessor"
```

#### 5. Verify the Live Deployment

Resolve the live service URL and verify IAM policy, unauthenticated rejection, and startup logs:

```bash
SERVICE_URL="$(gcloud run services describe "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --format="value(status.url)")"

gcloud run services get-iam-policy "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION"

curl -i "${SERVICE_URL}/api/jobs"

gcloud run services logs read "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --limit=50
```

Expected checks:

- `get-iam-policy` contains no `allUsers` or `allAuthenticatedUsers` binding. With IAP enabled, `roles/run.invoker` lists only the project IAP service agent `service-<project-number>@gcp-sa-iap.iam.gserviceaccount.com`.
- `curl -i "${SERVICE_URL}/api/jobs"` rejects unauthenticated access (`401`/`403` for IAM-only, or `302` redirect to Google sign-in with IAP).
- Startup logs contain `Configured auth token active via GBENCH_WEB_AUTH_TOKEN (not printed to stdout).` and never print the secret value.

To sign into the browser session gate, read the secret token once in a private terminal:

```bash
gcloud secrets versions access latest \
  --secret="$SECRET_NAME" \
  --project="$PROJECT_ID"
```

After signing in, verify in browser DevTools that the session cookie is `__Host-gbench_session` with `HttpOnly`, `Secure`, and `SameSite=Strict`. If a token is ever printed in a shared terminal or log, rotate it immediately by adding a new secret version (or delete the secret during teardown).

### Plugin-Extended Deployment

Install your `gbench.web.plugins` package in a derived image and pass `GBENCH_WEB_PLUGIN`. Because `deploy/Dockerfile` defaults `GBENCH_WEB_REMOTE_ONLY=true` and `_require_serving_target` checks `remote_only` before `managed_compute`, derived images whose plugin provides managed compute must set `GBENCH_WEB_REMOTE_ONLY=false` (plugins adding only SSO or storage without managed compute keep `GBENCH_WEB_REMOTE_ONLY=true`):

```bash
gcloud run deploy "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION" \
  --image="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/gbench-web-plugin:${IMAGE_TAG}" \
  --service-account="$SA_EMAIL" \
  --no-allow-unauthenticated \
  --port=8080 \
  --set-env-vars="GBENCH_WEB_PLUGIN=my_org_plugin,GBENCH_WEB_REMOTE_ONLY=false,GBENCH_GCS_BUCKET=${GCS_BUCKET},GBENCH_GCS_PREFIX=${GCS_PREFIX},GBENCH_WEB_TLS_ENABLED=true"
```

## Testing the Container Locally

Build the base image locally if you have not already built `"$IMAGE_URI"` above (substitute `"$IMAGE_URI"` in place of `gbench-web:latest` below if you already built it):

```bash
docker build -f deploy/Dockerfile -t gbench-web:latest .
```

Running the base image directly with neither `GBENCH_WEB_PLUGIN` nor `GBENCH_WEB_AUTH_TOKEN` + `GBENCH_WEB_ALLOWED_HOSTS` exits immediately with status 2 because the default `CMD` passes `--host 0.0.0.0`:

```bash
docker run --rm gbench-web:latest
```

To smoke-test vanilla hosted token mode locally on `127.0.0.1:8080` using the default `CMD` (`--host 0.0.0.0`), pass a 32+ character token and `GBENCH_WEB_ALLOWED_HOSTS=127.0.0.1,localhost`. If port `8080` is already busy on your workstation, map another host port such as `-p 127.0.0.1:8780:8080`.

```bash
docker run --rm -p 127.0.0.1:8080:8080 \
  -e GBENCH_WEB_AUTH_TOKEN=replace-with-at-least-32-character-secret-token \
  -e GBENCH_WEB_ALLOWED_HOSTS=127.0.0.1,localhost \
  gbench-web:latest
```

Verify the fail-closed endpoints from another terminal:

```bash
curl -i http://127.0.0.1:8080/api/health
# Expected: HTTP/1.1 200 OK

curl -i http://127.0.0.1:8080/api/jobs
# Expected: HTTP/1.1 401 Unauthorized

curl -i -H "Host: evil.example.com" http://127.0.0.1:8080/api/health
# Expected: HTTP/1.1 403 Forbidden
```

To smoke-test the base image on local loopback with your host `results/` directory and an auto-generated bootstrap token, create `results/` on the host first (otherwise Docker creates a missing bind-mount directory owned by `root`), override the command with `--host 127.0.0.1`, and pass `--user "$(id -u):$(id -g)"` so the container's non-root `gbench` user matches your host UID/GID on the bind mount:

```bash
mkdir -p "$PWD/results"

docker run -d --name gbench-web-test --network=host --user "$(id -u):$(id -g)" \
  -v "$PWD/results:/app/results" \
  gbench-web:latest \
  gbench-web --host 127.0.0.1 --port 8765 --results-dir /app/results

curl -fsS http://127.0.0.1:8765/api/health
docker rm -f gbench-web-test
```

## Plugin Entry-Point Contract (`PLUGIN_API_VERSION = 1`)

Third-party extensions register a factory under the `gbench.web.plugins` entry-point group in their own package `pyproject.toml`:

```toml
[project.entry-points."gbench.web.plugins"]
my_org_plugin = "my_org_gbench_plugin:create_bundle"
```

The factory receives `context: dict[str, Any]` (`results_dir`, `db_path`, `gcs_bucket`, `gcs_prefix`, `port`, `tls_enabled`, `remote_only`) and returns a `gbench.web.protocols.ProviderBundle` with `api_version = 1`.

## Cleanup and Teardown

With `deploy/.env` loaded, tear down the Cloud Run service, secret, and bucket IAM binding. If you ever granted a project-level `roles/secretmanager.secretAccessor` binding during troubleshooting, remove it **before** deleting the service account (deleting a service account rewrites IAM policy members to `deleted:serviceAccount:...`):

```bash
gcloud run services delete "$SERVICE_NAME" \
  --project="$PROJECT_ID" \
  --region="$REGION"

gcloud secrets delete "$SECRET_NAME" \
  --project="$PROJECT_ID"

gcloud storage buckets remove-iam-policy-binding "gs://${GCS_BUCKET}" \
  --project="$PROJECT_ID" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin"

# Run only if you previously granted a project-level secretAccessor binding:
# gcloud projects remove-iam-policy-binding "$PROJECT_ID" \
#   --member="serviceAccount:${SA_EMAIL}" \
#   --role="roles/secretmanager.secretAccessor"

gcloud iam service-accounts delete "$SA_EMAIL" \
  --project="$PROJECT_ID"
```

Optional cleanup: delete the Artifact Registry repository if you no longer need the container images. `gs://${GCS_BUCKET}` is **not** deleted by default so saved benchmark runs are preserved.

```bash
gcloud artifacts repositories delete "$AR_REPO" \
  --project="$PROJECT_ID" \
  --location="$REGION"

# Warning: permanently deletes gs://${GCS_BUCKET} and all stored benchmark runs.
# gcloud storage rm -r "gs://${GCS_BUCKET}" --project="$PROJECT_ID"
```
