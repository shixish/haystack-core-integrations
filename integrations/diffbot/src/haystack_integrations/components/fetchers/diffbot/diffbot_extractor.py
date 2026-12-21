# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Any, Literal

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret

from diffbot import Diffbot, DiffbotAsync, ExtractionError

logger = logging.getLogger(__name__)


@component
class DiffbotExtractor:
    """
    A component that uses the Diffbot Extract API to fetch URLs and return their content as Haystack Documents.

    You need a Diffbot token, a free one is available at [app.diffbot.com](https://app.diffbot.com/get-started).

    ### Usage example

    ```python
    from haystack_integrations.components.fetchers.diffbot import DiffbotExtractor
    from haystack.utils import Secret

    extractor = DiffbotExtractor(api_token=Secret.from_env_var("DIFFBOT_API_TOKEN"))
    result = extractor.run(urls=["https://www.diffbot.com"])
    documents = result["documents"]
    failed = result["meta"]["failed_results"]
    ```
    """

    def __init__(
        self,
        api_token: Secret = Secret.from_env_var("DIFFBOT_API_TOKEN"),
        *,
        api: str = "analyze",
        output_format: Literal["markdown", "json"] = "markdown",
        extract_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize the DiffbotExtractor component.

        :param api_token:
            Diffbot API token. Defaults to the `DIFFBOT_API_TOKEN` environment variable.
        :param api:
            The Diffbot Extract API to use: `analyze`, `article`, `product`, `discussion`, `job`, `image`,
            `video`, `list`, `event` or a custom API name.
        :param output_format:
            `markdown` returns LLM-friendly markdown in the Document content (the Extract API runs in `llm` mode);
            `json` returns the plain text of the standard Extract response.
        :param extract_params:
            Additional options passed to the Diffbot Extract API, such as `timeout` (in milliseconds), `fields`,
            `paging`, `max_pages`, `use_proxy` or `extra`.
            See the [Extract API reference](https://docs.diffbot.com/reference/extract-introduction).
        """
        self.api_token = api_token
        self.api = api
        self.output_format = output_format
        self.extract_params = extract_params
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
            api=self.api,
            output_format=self.output_format,
            extract_params=self.extract_params,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffbotExtractor":
        """
        Deserialize the component from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized component.
        """
        return default_from_dict(cls, data)

    @staticmethod
    def _to_documents(url: str, response: dict[str, Any]) -> list[Document]:
        documents = []
        for obj in response.get("objects", []):
            # In markdown (`llm`) mode the text is in `content`; in JSON mode it is in `text`.
            content = obj.get("content") or obj.get("text") or ""
            meta = {
                "url": obj.get("pageUrl") or url,
                "title": obj.get("title", ""),
                "type": obj.get("type"),
                "diffbot_uri": obj.get("diffbotUri"),
            }
            documents.append(Document(content=content, meta=meta))
        return documents

    @staticmethod
    def _record_failure(url: str, error: ExtractionError) -> dict[str, Any]:
        logger.warning("Diffbot could not extract {url}: {error}", url=url, error=str(error))
        return {"url": url, "error_code": error.error_code, "error": error.error}

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(
        self,
        urls: list[str],
        extract_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Extract the content of the given URLs using Diffbot.

        :param urls: URLs to extract.
        :param extract_params:
            Optional per-run override of extract options.
            If provided, fully replaces the init-time `extract_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents, one per extracted object, in the order of the input URLs.
            - `meta`: Dictionary with `failed_results`, a list of `{"url", "error_code", "error"}` entries for URLs
              that Diffbot could not extract.
        :raises ValueError: If the API token cannot be resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
            These errors are not caught per URL because they affect all requests.
        """
        self.warm_up()
        assert self._client is not None  # noqa: S101

        params = (extract_params if extract_params is not None else self.extract_params or {}).copy()
        documents: list[Document] = []
        failed: list[dict[str, Any]] = []
        for url in urls:
            try:
                response = self._client.extract(url, self.api, fmt=self.output_format, **params)
            except ExtractionError as e:
                failed.append(self._record_failure(url, e))
                continue
            documents.extend(self._to_documents(url, response))

        return {"documents": documents, "meta": {"failed_results": failed}}

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(
        self,
        urls: list[str],
        extract_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously extract the content of the given URLs using Diffbot.

        :param urls: URLs to extract.
        :param extract_params:
            Optional per-run override of extract options.
            If provided, fully replaces the init-time `extract_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents, one per extracted object, in the order of the input URLs.
            - `meta`: Dictionary with `failed_results`, a list of `{"url", "error_code", "error"}` entries for URLs
              that Diffbot could not extract.
        :raises ValueError: If the API token cannot be resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
            These errors are not caught per URL because they affect all requests.
        """
        await self.warm_up_async()
        client = self._async_client
        assert client is not None  # noqa: S101

        params = (extract_params if extract_params is not None else self.extract_params or {}).copy()

        async def _extract_one(url: str) -> tuple[list[Document], dict[str, Any] | None]:
            try:
                response = await client.extract(url, self.api, fmt=self.output_format, **params)
            except ExtractionError as e:
                return [], self._record_failure(url, e)
            return self._to_documents(url, response), None

        results = await asyncio.gather(*(_extract_one(url) for url in urls))
        documents = [doc for docs, _ in results for doc in docs]
        failed = [failure for _, failure in results if failure is not None]
        return {"documents": documents, "meta": {"failed_results": failed}}
