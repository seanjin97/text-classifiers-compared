# Sonnet 5.5 inference worker

One HTTP request → one [Anthropic Messages API](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) call → validated JSON. No database, queue, training or agent runtime. Each successful inference incurs Anthropic API charges.

## Run locally

Use Docker with BuildKit and an Anthropic API key with access to [`claude-sonnet-5-5`](https://platform.claude.com/docs/en/about-claude/models/overview). Run these Bash commands from the repository root.

```bash
docker build -t parcel-sonnet:demo .
read -rsp 'Anthropic API key: ' ANTHROPIC_API_KEY
echo
export ANTHROPIC_API_KEY
docker run --rm -p 127.0.0.1:8080:8080 -e ANTHROPIC_API_KEY parcel-sonnet:demo
```

Alternatively, install `python -m pip install -r requirements-demo.txt` in a Python 3.12 virtual environment and run `python demo.py` with the key exported. The server listens on all interfaces at `PORT` (default 8080). Limit access to trusted callers.

From a second terminal:

```bash
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS http://127.0.0.1:8080/infer \
  -H 'Content-Type: application/json' \
  -d '{"text":"PO liao at Jurong East, DO done at Bedok, later collect AMK"}'
```

Expected example:

```json
{"events":[{"label":"PICKED_UP","location":"Jurong East"},{"label":"DROPPED_OFF","location":"Bedok"}]}
```

- Send only `text`, 1–4,096 characters with at least one non-whitespace character. Input is sent to Anthropic. Use approved data only.
- Every event has a [label](labeling-guidelines.md) and a verbatim location or `null`. Requests and plans alone return `{"events":[]}`. Repeated labels are allowed.
- The [demo contract](adr/sonnet-worker.md) uses quotes. The offline benchmark uses character offsets. A valid quote can still be attached to the wrong event.
- HTTP 422 indicates invalid input. HTTP 502 covers upstream rejection, incomplete output or an unmatched quote. HTTP 503 means unavailable or rate limited. HTTP 504 means timeout. The worker never converts errors into empty classifications.
- `GET /healthz` checks the running process without calling Anthropic. It cannot validate the API key. The worker has no built-in caller authentication. Use the private deployment below for remote access.

## Deploy to Google Cloud Run

Example region Singapore. Use an authenticated Google Cloud CLI, Docker Buildx, a billing-enabled project and permissions to create services, repositories, service accounts, secrets and IAM bindings. Run in Bash with the key exported as above. No key belongs in an image or source file.

### One-time setup

```bash
PROJECT=your-project-id
REGION=asia-southeast1
SERVICE=parcel-sonnet
ACCOUNT="${SERVICE}@${PROJECT}.iam.gserviceaccount.com"
gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com
gcloud artifacts repositories create parcel-workers --repository-format=docker --location="$REGION"
gcloud iam service-accounts create "$SERVICE"
printf '%s' "${ANTHROPIC_API_KEY:?Export the API key first}" | \
  gcloud secrets create parcel-anthropic-key --replication-policy=automatic --data-file=-
unset ANTHROPIC_API_KEY
gcloud secrets add-iam-policy-binding parcel-anthropic-key \
  --member="serviceAccount:$ACCOUNT" --role=roles/secretmanager.secretAccessor
gcloud auth configure-docker "$REGION-docker.pkg.dev"
```

### Build and deploy

Reuse the shell variables above. Cloud Run provides `PORT`. Only the runtime service account needs access to the secret. This example pins secret version 1. After key rotation, redeploy with the new version.

```bash
IMAGE="$REGION-docker.pkg.dev/$PROJECT/parcel-workers/$SERVICE:$(git rev-parse --short HEAD)"
docker buildx build --platform linux/amd64 --push -t "$IMAGE" .
gcloud run deploy "$SERVICE" --region="$REGION" --image="$IMAGE" \
  --service-account="$ACCOUNT" --set-secrets=ANTHROPIC_API_KEY=parcel-anthropic-key:1 \
  --no-allow-unauthenticated --timeout=120s --concurrency=4 \
  --min-instances=0 --max-instances=2 --cpu=1 --memory=512Mi
```

### Call the private endpoint

The caller needs `roles/run.invoker` on this service. For a signed-in developer account, grant it if needed and make one billable test request.

```bash
gcloud run services add-iam-policy-binding "$SERVICE" --region="$REGION" \
  --member="user:$(gcloud config get-value account)" --role=roles/run.invoker
URL=$(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')
curl -fsS "$URL/infer" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  -H 'Content-Type: application/json' \
  -d '{"text":"PO liao at Jurong East, DO done at Bedok, later collect AMK"}'
```

For another workload, grant its service account the invoker role and supply a Google ID token with the service URL as audience. Tune concurrency and instance limits to your Anthropic quota. These settings do not cap total spend.

## Offline checks

```bash
docker run --rm --network none -i parcel-sonnet:demo python - -v < tests/demo_worker.py
```

The tests mock Anthropic and check the outbound schema, Unicode, missing locations, empty results, invalid input, truncation, timeouts and provider errors. Run the live request separately to verify model access.
