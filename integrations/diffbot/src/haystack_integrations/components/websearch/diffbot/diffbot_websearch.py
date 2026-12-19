# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret

from diffbot import Diffbot, DiffbotAsync

logger = logging.getLogger(__name__)


@component
class DiffbotWebSearch:
    """
    A component that uses Diffbot to search the web and return results as Haystack Documents.

    This component wraps the Diffbot Web Search API. You need a Diffbot token, a free one is available at
    [app.diffbot.com](https://app.diffbot.com/get-started).

    ### Usage example

    ```python
    from haystack_integrations.components.websearch.diffbot import DiffbotWebSearch
    from haystack.utils import Secret

    websearch = DiffbotWebSearch(
        api_token=Secret.from_env_var("DIFFBOT_API_TOKEN"),
        top_k=5,
    )
    result = websearch.run(query="What is Haystack by deepset?")
    documents = result["documents"]
    links = result["links"]
    ```
    """

    def __init__(
        self,
        api_token: Secret = Secret.from_env_var("DIFFBOT_API_TOKEN"),
        top_k: int | None = 10,
        search_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize the DiffbotWebSearch component.

        :param api_token:
            Diffbot API token. Defaults to the `DIFFBOT_API_TOKEN` environment variable.
        :param top_k:
            Maximum number of results to return. Sent as `num_results` unless `search_params` already sets it.
        :param search_params:
            Additional keyword arguments passed to the Diffbot Web Search API.
            See the [Diffbot docs](https://docs.diffbot.com) for details.
            Supported keys: `num_results`, `max_tokens`, and `snippet_length`
            (one of `short`, `medium`, `long`, `full`).
        """
        self.api_token = api_token
        self.top_k = top_k
        self.search_params = search_params
        self._client: Diffbot | None = None
        self._async_client: DiffbotAsync | None = None

    def warm_up(self) -> None:
        """
        Initialize the Diffbot sync client.

        Called automatically on first use. Can be called explicitly to avoid cold-start latency.

        :raises ValueError: If the API token cannot be resolved from the environment.
        """
        if self._client is None:
            self._client = Diffbot(token=self.api_token.resolve_value())

    async def warm_up_async(self) -> None:
        """
        Initialize the Diffbot async client.

        :raises ValueError: If the API token cannot be resolved from the environment.
        """
        if self._async_client is None:
            self._async_client = DiffbotAsync(token=self.api_token.resolve_value())

    def close(self) -> None:
        """Close the Diffbot sync client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """Close the Diffbot async client."""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the component to a dictionary.

        :returns: Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            api_token=self.api_token,
            top_k=self.top_k,
            search_params=self.search_params,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffbotWebSearch":
        """
        Deserialize the component from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized component.
        """
        return default_from_dict(cls, data)

    def _build_params(self, search_params: dict[str, Any] | None) -> dict[str, Any]:
        params = (search_params if search_params is not None else self.search_params or {}).copy()
        if "num_results" not in params and self.top_k is not None:
            params["num_results"] = self.top_k
        return params

    @component.output_types(documents=list[Document], links=list[str])
    def run(
        self,
        query: str,
        search_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Search the web using Diffbot and return results as Documents.

        :param query: Search query string.
        :param search_params:
            Optional per-run override of search parameters.
            If provided, fully replaces the init-time `search_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents containing search result content.
            - `links`: List of URLs from the search results.
        :raises ValueError: If the API token cannot be resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        response = self._client.web_search(query, **self._build_params(search_params))
        return self._parse_response(response)

    @component.output_types(documents=list[Document], links=list[str])
    async def run_async(
        self,
        query: str,
        search_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously search the web using Diffbot and return results as Documents.

        :param query: Search query string.
        :param search_params:
            Optional per-run override of search parameters.
            If provided, fully replaces the init-time `search_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents containing search result content.
            - `links`: List of URLs from the search results.
        :raises ValueError: If the API token cannot be resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
        """
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        response = await self._async_client.web_search(query, **self._build_params(search_params))
        return self._parse_response(response)

    @staticmethod
    def _parse_response(response: dict[str, Any]) -> dict[str, Any]:
        """
        Convert a Diffbot web search response to Haystack Documents and links.

        :param response: Diffbot web search response dictionary.
        :returns: Dictionary with `documents` and `links` keys.
        """
        documents: list[Document] = []
        links: list[str] = []

        for result in response.get("search_results", []):
            url = result.get("pageUrl", "")
            meta = {"title": result.get("title", ""), "url": url, "date": result.get("date")}
            documents.append(Document(content=result.get("content", ""), meta=meta, score=result.get("score")))
            if url:
                links.append(url)

        return {"documents": documents, "links": links}
