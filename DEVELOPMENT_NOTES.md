# Development notes

## Studio AI website generation

The root `index.html` builder connects to the deployed FastAPI backend at:

- Production frontend: `https://79bfzynj2z-web.github.io/ai-website-agency/`
- Backend: `https://studio-ai-backend-v9ff.onrender.com`
- Generation endpoint: `POST https://studio-ai-backend-v9ff.onrender.com/api/generate`

The endpoint accepts the `GenerateRequest` model from `backend/main.py`. Send a
JSON object with exactly these fields:

```json
{
  "business_name": "Northline Coffee",
  "business_type": "Neighborhood coffee shop",
  "description": "Carefully roasted coffee and fresh pastries.",
  "design_preference": "Warm and natural",
  "email": "hello@example.com"
}
```

Successful responses contain `title`, `html`, `css`, `js`, and `model`. The
frontend puts the returned HTML, CSS, and JavaScript into a sandboxed iframe;
the watermark and three-minute preview timer remain in the parent page. The
sample enquiry button continues to submit its brief to Formspree independently
of website generation.

The browser only calls this backend and never receives `GROQ_API_KEY`. Keep
that credential configured as a secret in the backend hosting environment.
The backend's `CORS_ORIGINS` must include the exact origin serving this page:
`https://79bfzynj2z-web.github.io` (the site path is not part of the origin).
The backend defaults also retain the previous GitHub Pages origin and local
development origins.

## Generated-site quality

The generation prompt selects industry-specific page structure and art
direction for fashion, hospitality, technology, and professional services.
Fashion prompts include a small set of curated Unsplash image URLs with
instructions to use image fallbacks; other industries should use only exact
image URLs supplied with their brief or a CSS-built visual. The backend checks
that generated markup has a semantic `main` landmark and `h1`, non-empty CSS,
unique IDs, working in-page links, and no embedded style/script/form markup
before returning it. Invalid provider output is returned as a safe generation
error rather than a broken preview.

The CYTC fashion showcase case is covered by `backend/test_main.py`, which
checks that the clothing-brand brief receives editorial fashion direction and
the curated image references without changing the existing frontend/API
contract.

## Debugging the connection

1. In browser Developer Tools, inspect the Network request to `/api/generate`
   and confirm the JSON body uses the five field names above. The page's
   accessible builder status reports backend validation and generation errors.
2. A browser CORS or network error usually means the site origin is missing
   from backend `CORS_ORIGINS`, or the backend cannot be reached. Check the
   deployed backend's `/health` endpoint and hosting logs.
3. HTTP `429` means the backend rate limit was reached; wait for its
   `Retry-After` interval. Provider and server errors are reported by the API
   without exposing provider credentials.
4. To run backend tests locally, install `backend/requirements.txt` and run
   `pytest -q backend` from the repository root.
