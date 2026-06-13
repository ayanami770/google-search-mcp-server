import json
import logging
import re

import gradio as gr
from dotenv import load_dotenv
from langchain_google_community import GoogleSearchAPIWrapper

load_dotenv()

logger = logging.getLogger(__name__)

# Google Custom Search JSON API allows num between 1 and 10 only.
MAX_NUM_RESULTS = 10

# Build the wrapper once at module load (after load_dotenv so credentials are set).
# Each instantiation triggers googleapiclient discovery/service construction.
_search = GoogleSearchAPIWrapper()


def _mask_api_key(message: str) -> str:
    """Mask the developerKey value that googleapiclient embeds in request URLs."""
    return re.sub(r"(key=)[^&\s]+", r"\1***", message)


def perform_web_search(query: str, num_results: int = 10):
    """
    Performs a web search using the Google Search API, ideal for general queries, news, articles, and online content.
    Use this for broad information gathering, recent events, or when you need diverse web sources.
    Maximum 10 results per request.

    Args:
        query (str): Search query (max 400 chars, 50 words)
        num_results (int): Number of results (1-10, default 10)

    Returns:
        str: Search results
    """

    # gr.Number may pass a float; the Google CSE num parameter requires an
    # integer in [1, 10]. Coerce and clamp to avoid HTTP 400 errors.
    num_results = max(1, min(int(num_results), MAX_NUM_RESULTS))

    try:
        results = _search.results(query=query, num_results=num_results)
    except Exception as exc:
        # The underlying HttpError __str__ contains the request URL, which
        # includes the API key as a `key=...` query parameter. Mask it before
        # logging and never expose the raw error (and key) to the MCP client/UI.
        logger.error("Web search failed: %s", _mask_api_key(str(exc)))
        return json.dumps(
            {"error": "Web search failed. Please try again later."},
            indent=2,
            ensure_ascii=False,
        )

    return json.dumps(
        results,
        indent=2,
        ensure_ascii=False,
    )


demo = gr.Interface(
    fn=perform_web_search,
    inputs=[gr.Text(), gr.Number(value=10, precision=0, minimum=1, maximum=MAX_NUM_RESULTS)],
    outputs=gr.Textbox(),
)

if __name__ == "__main__":
    demo.launch(mcp_server=True)
