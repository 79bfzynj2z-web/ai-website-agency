import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import (
    GROQ_API_URL,
    GROQ_MODEL,
    GenerateRequest,
    GenerationOutput,
    app,
    build_generation_prompt,
    build_system_prompt,
    rate_limiter,
    validate_output,
)


client = TestClient(app)


VALID_BRIEF = {
    "business_name": "Northline Coffee",
    "business_type": "Neighborhood coffee shop",
    "description": "Carefully roasted coffee and fresh pastries.",
    "design_preference": "Warm and natural",
    "email": "hello@example.com",
}


VALID_PROVIDER_CONTENT = json.dumps(
    {
        "title": "Northline Coffee",
        "html": "<main><h1>Northline Coffee</h1></main>",
        "css": "main { color: #222; }",
        "js": "",
    }
)


def valid_output_data(**changes):
    output = {
        "title": "PRIVATE_OUTPUT_MARKER",
        "html": "<main><h1>PRIVATE_OUTPUT_MARKER</h1></main>",
        "css": "main { color: #222; }",
        "js": "",
    }
    output.update(changes)
    return output


class MockGroqClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.request = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    async def post(self, url, *, headers, json):
        self.request = {"url": url, "headers": headers, "json": json}
        if self.error:
            raise self.error
        return self.response


def provider_response(
    status_code=200, content=VALID_PROVIDER_CONTENT, body=None, headers=None
):
    if body is None:
        body = {"choices": [{"message": {"content": content}}]}
    return httpx.Response(
        status_code,
        json=body,
        headers=headers,
        request=httpx.Request("POST", GROQ_API_URL),
    )


@pytest.fixture
def allow_generation():
    with patch("backend.main.enforce_rate_limit", new=AsyncMock()):
        yield


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@patch(
    "backend.main.call_groq",
    new=AsyncMock(
        return_value=GenerationOutput(
            title="Northline Coffee",
            html="<main><h1>Northline Coffee</h1></main>",
            css="main { color: #222; }",
            js="",
        )
    ),
)
def test_generate():
    response = client.post("/generate", json=VALID_BRIEF)
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Northline Coffee"
    assert "<h1>" in body["html"]
    assert body["css"]


def test_api_generate_preserves_response_contract():
    generated = GenerationOutput(
        title="Northline Coffee",
        html="<main><h1>Northline Coffee</h1></main>",
        css="main { color: #222; }",
        js="",
    )
    with patch("backend.main.call_groq", new=AsyncMock(return_value=generated)):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 200
    assert set(response.json()) == {"title", "html", "css", "js", "model"}


def test_call_groq_uses_expected_chat_completions_request(allow_generation):
    groq_client = MockGroqClient(response=provider_response())
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch("backend.main.httpx.AsyncClient", return_value=groq_client),
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 200
    assert groq_client.request["url"] == GROQ_API_URL
    assert groq_client.request["headers"]["Authorization"] == (
        "Bearer test-key-not-a-secret"
    )
    payload = groq_client.request["json"]
    assert payload["model"] == GROQ_MODEL
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert payload["response_format"] == {"type": "json_object"}
    assert "json" in payload["messages"][0]["content"].lower()


def test_api_generate_reports_missing_groq_key_without_calling_provider(
    caplog, allow_generation
):
    with patch("backend.main.GROQ_API_KEY", ""):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 503
    assert response.json() == {
        "error": "AI generation is not configured on the server."
    }
    assert "Groq API key is not configured" in caplog.text


@pytest.mark.parametrize(
    ("groq_client", "expected_status", "log_marker"),
    [
        (
            MockGroqClient(error=httpx.ConnectError("synthetic transport detail")),
            502,
            "error_type=ConnectError",
        ),
        (
            MockGroqClient(
                response=provider_response(
                    status_code=401,
                    body={"error": "synthetic upstream detail"},
                )
            ),
            502,
            "status_code=401",
        ),
        (
            MockGroqClient(response=provider_response(body={"choices": []})),
            502,
            "stage=response_extraction "
            "validation_reason=provider_response_shape_invalid error_type=IndexError",
        ),
        (
            MockGroqClient(response=provider_response(content=None)),
            502,
            "stage=response_extraction "
            "validation_reason=provider_response_shape_invalid error_type=TypeError",
        ),
        (
            MockGroqClient(
                response=httpx.Response(
                    200,
                    content=b"synthetic invalid provider JSON",
                    request=httpx.Request("POST", GROQ_API_URL),
                )
            ),
            502,
            "stage=provider_json_decode "
            "validation_reason=provider_response_invalid_json "
            "error_type=JSONDecodeError",
        ),
        (
            MockGroqClient(response=provider_response(content="not JSON")),
            502,
            "stage=model_json_parse "
            "validation_reason=model_content_invalid_json error_type=ValueError",
        ),
        (
            MockGroqClient(
                response=provider_response(
                    content='{"html":"<main><h1>Title</h1></main>","css":"main { color: #222; }"}'
                )
            ),
            502,
            "stage=generation_output_validation "
            "validation_reason=output_schema_invalid error_type=ValidationError",
        ),
        (
            MockGroqClient(
                response=provider_response(
                    content='{"title":"No CSS","html":"<main><h1>Title</h1></main>","css":" "}'
                )
            ),
            502,
            "stage=generation_output_validation "
            "validation_reason=output_missing_required_content "
            "error_type=GenerationOutputValidationError",
        ),
    ],
)
def test_api_generate_logs_safe_provider_failure_details(
    groq_client, expected_status, log_marker, caplog, allow_generation
):
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch("backend.main.httpx.AsyncClient", return_value=groq_client),
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == expected_status
    assert log_marker in caplog.text
    assert "synthetic upstream detail" not in response.text
    assert "synthetic upstream detail" not in caplog.text
    assert "synthetic transport detail" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


def invalid_fragment_provider_content():
    return json.dumps(
        valid_output_data(
            html=(
                '<main><h1>PRIVATE_OUTPUT_MARKER</h1>'
                '<a href="#missing">PRIVATE_OUTPUT_MARKER</a></main>'
            )
        )
    )


def test_api_generate_retries_invalid_output_once_and_succeeds(allow_generation, caplog):
    first_client = MockGroqClient(
        response=provider_response(content=invalid_fragment_provider_content())
    )
    second_client = MockGroqClient(response=provider_response())
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch(
            "backend.main.httpx.AsyncClient",
            side_effect=[first_client, second_client],
        ) as async_client_factory,
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 200
    assert set(response.json()) == {"title", "html", "css", "js", "model"}
    assert async_client_factory.call_count == 2
    retry_prompt = second_client.request["json"]["messages"][1]["content"]
    assert "Business name: Northline Coffee" in retry_prompt
    assert "Validation reason code: html_broken_fragment_link" in retry_prompt
    assert "Regenerate the complete website" in retry_prompt
    assert "matching every in-page anchor link" in retry_prompt
    assert "ensuring all IDs are unique" in retry_prompt
    assert "PRIVATE_OUTPUT_MARKER" not in retry_prompt
    assert "PRIVATE_OUTPUT_MARKER" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


def test_api_generate_returns_safe_error_when_validation_retry_is_invalid(
    allow_generation, caplog
):
    first_client = MockGroqClient(
        response=provider_response(content=invalid_fragment_provider_content())
    )
    second_client = MockGroqClient(
        response=provider_response(content=invalid_fragment_provider_content())
    )
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch(
            "backend.main.httpx.AsyncClient",
            side_effect=[first_client, second_client],
        ) as async_client_factory,
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 502
    assert response.json() == {
        "error": "The generation provider returned an invalid response."
    }
    assert async_client_factory.call_count == 2
    assert "PRIVATE_OUTPUT_MARKER" not in response.text
    assert "PRIVATE_OUTPUT_MARKER" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


@pytest.mark.parametrize(
    ("first_client", "expected_status"),
    [
        (MockGroqClient(error=httpx.ConnectError("synthetic transport detail")), 502),
        (MockGroqClient(error=httpx.ReadTimeout("synthetic timeout detail")), 504),
        (MockGroqClient(response=provider_response(status_code=429)), 429),
    ],
)
def test_api_generate_does_not_retry_provider_failures(
    first_client, expected_status, allow_generation
):
    unused_valid_client = MockGroqClient(response=provider_response())
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch(
            "backend.main.httpx.AsyncClient",
            side_effect=[first_client, unused_valid_client],
        ) as async_client_factory,
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == expected_status
    assert async_client_factory.call_count == 1


@pytest.mark.parametrize(
    ("output_changes", "reason_code", "max_output_chars"),
    [
        ({"title": " "}, "output_missing_required_content", 60000),
        (
            {"css": "x" * 80},
            "output_combined_size_limit",
            100,
        ),
        (
            {"html": "<html><main><h1>PRIVATE_OUTPUT_MARKER</h1></main></html>"},
            "html_document_wrapper",
            60000,
        ),
        (
            {"html": "<section><h1>PRIVATE_OUTPUT_MARKER</h1></section>"},
            "html_missing_main_or_h1",
            60000,
        ),
        (
            {
                "html": "<main><h1>PRIVATE_OUTPUT_MARKER</h1>"
                "<form></form></main>"
            },
            "html_disallowed_markup_or_attribute",
            60000,
        ),
        (
            {"css": "@import url('https://private.example/style.css');"},
            "css_external_import",
            60000,
        ),
        (
            {"js": "fetch('https://private.example/');"},
            "js_disallowed_operation",
            60000,
        ),
        (
            {
                "html": '<main><h1 id="duplicate">PRIVATE_OUTPUT_MARKER</h1>'
                '<p id="duplicate">Content</p></main>'
            },
            "html_duplicate_ids",
            60000,
        ),
        (
            {
                "html": '<main><h1>PRIVATE_OUTPUT_MARKER</h1>'
                '<a href="#missing">Link</a></main>'
            },
            "html_broken_fragment_link",
            60000,
        ),
        (
            {
                "html": "<main><h1>PRIVATE_OUTPUT_MARKER</h1>"
                "<p>api_key=PRIVATE_OUTPUT_MARKER</p></main>"
            },
            "output_suspicious_secret",
            60000,
        ),
    ],
)
def test_output_rejections_log_fixed_reason_codes(
    output_changes, reason_code, max_output_chars, caplog, allow_generation
):
    content = json.dumps(valid_output_data(**output_changes))
    groq_client = MockGroqClient(response=provider_response(content=content))
    brief = {
        **VALID_BRIEF,
        "description": "PRIVATE_PROMPT_MARKER used only for log-safety testing.",
    }
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch("backend.main.MAX_OUTPUT_CHARS", max_output_chars),
        patch("backend.main.httpx.AsyncClient", return_value=groq_client),
    ):
        response = client.post("/api/generate", json=brief)

    assert response.status_code == 502
    assert reason_code in caplog.text
    assert (
        "stage=generation_output_validation "
        f"validation_reason={reason_code} "
        "error_type=GenerationOutputValidationError"
    ) in caplog.text
    assert "PRIVATE_PROMPT_MARKER" not in caplog.text
    assert "PRIVATE_OUTPUT_MARKER" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


@pytest.mark.parametrize(
    ("retry_after", "expected_retry_after"),
    [
        ("12", "12"),
        ("Sun, 06 Nov 1994 08:49:37 GMT", "Sun, 06 Nov 1994 08:49:37 GMT"),
        ("not-a-retry-value", None),
        (None, None),
    ],
)
def test_api_generate_preserves_groq_429_and_safe_retry_after(
    retry_after, expected_retry_after, caplog, allow_generation
):
    headers = {"Retry-After": retry_after} if retry_after is not None else None
    groq_client = MockGroqClient(
        response=provider_response(
            status_code=429,
            body={"error": "synthetic provider limit detail"},
            headers=headers,
        )
    )
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch("backend.main.httpx.AsyncClient", return_value=groq_client),
    ):
        response = client.post(
            "/api/generate",
            json=VALID_BRIEF,
            headers={"Origin": "https://79bfzynj2z-web.github.io"},
        )

    assert response.status_code == 429
    assert response.json() == {
        "error": "The generation provider is rate limited. Please try again later."
    }
    if expected_retry_after is None:
        assert "Retry-After" not in response.headers
        assert "retry_after=unavailable" in caplog.text
    else:
        assert response.headers["Retry-After"] == expected_retry_after
        assert f"retry_after={expected_retry_after}" in caplog.text
    assert response.headers["Access-Control-Expose-Headers"] == "Retry-After"
    assert "synthetic provider limit detail" not in response.text
    assert "synthetic provider limit detail" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


def test_api_generate_maps_groq_timeout_to_504_and_logs_category(
    caplog, allow_generation
):
    groq_client = MockGroqClient(error=httpx.ReadTimeout("synthetic timeout detail"))
    with (
        patch("backend.main.GROQ_API_KEY", "test-key-not-a-secret"),
        patch("backend.main.httpx.AsyncClient", return_value=groq_client),
    ):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 504
    assert "error_type=ReadTimeout" in caplog.text
    assert "synthetic timeout detail" not in caplog.text
    assert "test-key-not-a-secret" not in caplog.text


def test_cytc_fashion_prompt_includes_editorial_direction_and_curated_images():
    brief = GenerateRequest(
        business_name="CYTC",
        business_type="Independent clothing label",
        description="A fictional clothing brand focused on considered everyday pieces.",
        design_preference="Premium editorial, sophisticated and minimal",
        email="hello@example.com",
    )

    prompt = build_generation_prompt(brief)

    assert "Business name: CYTC" in prompt
    assert "FASHION / APPAREL" in prompt
    assert "premium editorial storefront" in prompt
    assert "collections" in prompt.lower() or "collection" in prompt.lower()
    assert "https://images.unsplash.com/photo-1539109136881-3be0616acf4b" in prompt
    assert "never make up a URL" in prompt
    assert "aria-expanded/aria-controls" in build_system_prompt()
    assert "placeholder text" in build_system_prompt()


def test_system_prompt_steers_javascript_to_safe_local_interactions():
    prompt = build_system_prompt()

    for prohibited_operation in (
        "fetch",
        "XMLHttpRequest",
        "WebSocket",
        "eval",
        "Function",
        "document.write",
        "parent.document",
        "top.document",
    ):
        assert prohibited_operation in prompt
    assert "local DOM operations" in prompt
    assert "event listeners" in prompt
    assert "classList" in prompt
    assert "aria-expanded" in prompt


def test_industry_prompts_have_distinct_section_guidance():
    industry_cases = [
        ("Restaurant", "menu", "atmosphere"),
        ("Software platform", "product", "use cases"),
        ("Photography studio", "portfolio", "contact section"),
    ]

    for business_type, first_marker, second_marker in industry_cases:
        brief = GenerateRequest(
            **{
                **VALID_BRIEF,
                "business_type": business_type,
                "description": f"A local {business_type.lower()} serving its community.",
            }
        )
        prompt = build_generation_prompt(brief).lower()
        assert first_marker in prompt
        assert second_marker in prompt


def test_industry_detection_does_not_match_partial_words():
    brief = GenerateRequest(
        **{
            **VALID_BRIEF,
            "business_type": "Local business",
            "description": "We take a thoughtful approach to serving our neighborhood.",
        }
    )

    assert "OTHER INDUSTRY" in build_generation_prompt(brief)


def test_validate_output_requires_semantic_html_and_css():
    with pytest.raises(ValueError, match="main landmark"):
        validate_output(
            {"title": "Incomplete", "html": "<div>Just a div</div>", "css": "div {}"}
        )
    with pytest.raises(ValueError, match="missing a title, HTML, or CSS"):
        validate_output(
            {"title": "Missing CSS", "html": "<main><h1>Title</h1></main>", "css": " "}
        )


def test_validate_output_rejects_broken_internal_navigation():
    with pytest.raises(ValueError, match="broken in-page link"):
        validate_output(
            {
                "title": "Broken navigation",
                "html": '<main><h1>Title</h1><a href="#missing">Explore</a></main>',
                "css": "main { color: #222; }",
            }
        )


def test_validate_output_allows_lowercase_function_declaration_and_expression():
    output = {
        "title": "Sample",
        "html": "<main><h1>Title</h1></main>",
        "css": "main { color: #222; }",
        "js": "function render() {}\nconst handler = function() {};",
    }

    assert validate_output(output).js == output["js"]


@pytest.mark.parametrize(
    "js",
    [
        "fetch('/endpoint');",
        "new XMLHttpRequest();",
        "new WebSocket('wss://example.test');",
        "eval('code');",
        "new Function('return 1');",
        "document.write('content');",
        "parent.document.title;",
        "top.document.title;",
    ],
)
def test_validate_output_rejects_restricted_javascript_operations(js):
    with pytest.raises(ValueError, match="disallowed operation"):
        validate_output(
            {
                "title": "Sample",
                "html": "<main><h1>Title</h1></main>",
                "css": "main { color: #222; }",
                "js": js,
            }
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"html": "<main><h1>Title</h1><form action=\"/submit\"></form></main>"},
        {"css": "@import url('https://example.com/font.css');"},
        {"js": "fetch('https://example.com/collect');"},
    ],
)
def test_validate_output_rejects_unsupported_or_external_behavior(changes):
    output = {
        "title": "Sample",
        "html": "<main><h1>Title</h1></main>",
        "css": "main { color: #222; }",
        "js": "",
    }
    output.update(changes)
    with pytest.raises(ValueError):
        validate_output(output)


@patch(
    "backend.main.call_groq",
    new=AsyncMock(
        return_value=GenerationOutput(
            title="Northline Coffee",
            html="<main><h1>Fresh coffee</h1></main>",
            css="main { color: green; }",
            js="",
        )
    ),
)
def test_revise_accepts_aliases():
    payload = {
        **VALID_BRIEF,
        "instruction": "Make the hero text warmer",
        "current_html": "<main><h1>Old heading</h1></main>",
        "current_css": "main {}",
    }
    response = client.post("/api/revise", json=payload)
    assert response.status_code == 200
    assert "Fresh coffee" in response.json()["html"]


def test_generate_rejects_invalid_brief():
    payload = {**VALID_BRIEF, "business_name": " "}
    response = client.post("/generate", json=payload)
    assert response.status_code == 422


def test_generate_rejects_invalid_email():
    payload = {**VALID_BRIEF, "email": "not-an-email"}
    response = client.post("/generate", json=payload)
    assert response.status_code == 422


def test_rate_limit():
    original_limit = rate_limiter.limit
    original_hits = rate_limiter._hits
    rate_limiter.limit = 1
    rate_limiter._hits = __import__("collections").defaultdict(__import__("collections").deque)
    try:
        with patch("backend.main.call_groq", new=AsyncMock(
            return_value=GenerationOutput(title="Test", html="<main>Test</main>")
        )):
            first = client.post("/generate", json=VALID_BRIEF)
            second = client.post("/generate", json=VALID_BRIEF)
        assert first.status_code == 200
        assert second.status_code == 429
        assert "Retry-After" in second.headers
    finally:
        rate_limiter.limit = original_limit
        rate_limiter._hits = original_hits
