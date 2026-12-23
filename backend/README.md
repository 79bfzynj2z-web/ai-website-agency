# Studio AI FastAPI Backend

This backend provides secure server-side calls to Groq for the Studio AI website
sample generator. It is not required to serve the existing static GitHub Pages
homepage. Deploy it separately on a Python hosting platform.

## Configuration

Set environment variables before starting the server:

- `GROQ_API_KEY` (required): a Groq API key. Never place this in browser JavaScript.
- `GROQ_MODEL`: defaults to `openai/gpt-oss-120b`.
- `GROQ_API_URL`: defaults to `https://api.groq.com/openai/v1/chat/completions`.
- `CORS_ORIGINS`: comma-separated frontend origins.
- `RATE_LIMIT_REQUESTS`: requests allowed per IP in the window (default `10`).
- `RATE_LIMIT_WINDOW_SECONDS`: rate-limit window (default `60`).
- `MAX_OUTPUT_CHARS`: combined generated HTML/CSS/JS limit (default `60000`).
- `GROQ_MAX_TOKENS`: provider output token limit (default `4000`).

Example:

```bash
export GROQ_API_KEY="your-groq-api-key"
export CORS_ORIGINS="https://79bfzynj2z.github.io,https://79bfzynj2z-web.github.io,http://localhost:8000"
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Run locally from the repository root. The browser frontend must use HTTPS and
call the deployed backend origin. For GitHub Pages, add the backend URL to
`CORS_ORIGINS` and connect the existing builder UI to `/generate` and `/revise`.

## API

### `GET /health`

Returns service status and the configured model name.

### `POST /generate`

```json
{
  "business_name": "Northline Coffee",
  "business_type": "Neighborhood coffee shop",
  "description": "Carefully roasted coffee and fresh pastries.",
  "design_preference": "Warm and natural",
  "email": "hello@example.com"
}
```

Response:

```json
{
  "title": "Northline Coffee",
  "html": "<main>...</main>",
  "css": "/* CSS */",
  "js": "",
  "model": "openai/gpt-oss-120b"
}
```

### `POST /revise`

Send the same brief fields plus:

- `revision_request`: a plain-language requested change.
- `previous_html`: the last generated HTML.
- `previous_css`: the last generated CSS.
- `previous_js`: the last generated JavaScript.

`POST /revision` is also available as an alias.

## Validation and safety

The backend validates request lengths and email addresses, strips control
characters, limits provider output, rejects document wrappers and apparent
secrets in generated code, and applies an in-memory per-IP basic rate limit.
The in-memory limiter is suitable for a single process; use a shared Redis store
for multiple workers or replicas.

Rate-limit responses use HTTP `429` and `Retry-After`. Provider failures return
safe `502` or `504` responses and never expose the provider's raw error details
or server secrets.

## Install and test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pytest -q backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
