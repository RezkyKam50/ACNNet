# pip install openai
import os
from openai import OpenAI

base_url = os.environ["FUGU_BASE_URL"].rstrip("/")
if not base_url.endswith("/v1"):
    base_url = f"{base_url}/v1"

client = OpenAI(
    api_key=os.environ["FUGU_API_KEY"],
    base_url=base_url,
)
# class OpenAI(
#     *,
#     api_key: str | (() -> str) | None = None,
#     admin_api_key: str | None = None,
#     workload_identity: WorkloadIdentity | None = None,
#     organization: str | None = None,
#     project: str | None = None,
#     webhook_secret: str | None = None,
#     provider: _Provider | None = None,
#     base_url: str | URL | None = None,
#     websocket_base_url: str | URL | None = None,
#     timeout: float | Timeout | NotGiven | None = not_given,
#     max_retries: int = DEFAULT_MAX_RETRIES,
#     default_headers: Mapping[str, str] | None = None,
#     default_query: Mapping[str, object] | None = None,
#     http_client: Client | None = None,
#     _strict_response_validation: bool = False,
#     _enforce_credentials: bool = True
# )
with client.responses.stream(
    model="fugu-ultra",
    input="Explain why streaming is useful in three short bullets.",
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)

    # Full response object assembled from the stream.
    response = stream.get_final_response()

print()
print(response)