# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.utils import Secret

from diffbot import Diffbot, DiffbotAsync

logger = logging.getLogger(__name__)

_RESERVED_PARAMS = ("format", "raw", "size")


@component
class DiffbotKnowledgeGraphRetriever:
    """
    A component that queries the Diffbot Knowledge Graph with DQL and returns the entities as Haystack Documents.

    The `query` is a [Diffbot Query Language (DQL)](https://docs.diffbot.com/docs/dql-quickstart) string, not
    natural language. Each returned Document has the entity description (or summary, or name) as content, and the
    full Knowledge Graph entity in `meta["entity"]`.

    You need a Diffbot token, a free one is available at [app.diffbot.com](https://app.diffbot.com/get-started).

    ### Usage example

    ```python
    from haystack_integrations.components.retrievers.diffbot import DiffbotKnowledgeGraphRetriever
    from haystack.utils import Secret

    retriever = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_env_var("DIFFBOT_API_TOKEN"), top_k=3)
    result = retriever.run(query='type:Organization name:"Diffbot"')
    documents = result["documents"]
    ```
    """

    def __init__(
        self,
        api_token: Secret = Secret.from_env_var("DIFFBOT_API_TOKEN"),
        *,
        top_k: int = 10,
        dql_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize the DiffbotKnowledgeGraphRetriever component.

        :param api_token:
            Diffbot API token. Defaults to the `DIFFBOT_API_TOKEN` environment variable.
        :param top_k:
            Maximum number of results to return.
        :param dql_params:
            Additional keyword arguments passed to the Diffbot DQL API, such as `from_`, `filter`, `type`, `col`,
            `jsonmode`, `cluster`, `non_canonical_facts`, `no_dedup_articles` or `extra`.
            `format`, `raw` and `size` are not allowed: the component always requests JSON and `top_k` sets the size.
        :raises ValueError: If `dql_params` contains `format`, `raw` or `size`.
        """
        self._validate_params(dql_params)
        self.api_token = api_token
        self.top_k = top_k
        self.dql_params = dql_params
        self._client: Diffbot | None = None
        self._async_client: DiffbotAsync | None = None

    @staticmethod
    def _validate_params(params: dict[str, Any] | None) -> None:
        reserved = [key for key in _RESERVED_PARAMS if params and key in params]
        if reserved:
            msg = (
                f"`dql_params` must not contain {reserved}: the component always requests JSON "
                "and `top_k` sets the size."
            )
            raise ValueError(msg)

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
            dql_params=self.dql_params,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffbotKnowledgeGraphRetriever":
        """
        Deserialize the component from a dictionary.

        :param data: Dictionary to deserialize from.
        :returns: Deserialized component.
        """
        return default_from_dict(cls, data)

    def _build_params(self, dql_params: dict[str, Any] | None) -> dict[str, Any]:
        self._validate_params(dql_params)
        return (dql_params if dql_params is not None else self.dql_params or {}).copy()

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    def run(
        self,
        query: str,
        top_k: int | None = None,
        dql_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Run a DQL query against the Diffbot Knowledge Graph.

        :param query: A DQL query string, for example `type:Organization name:"Diffbot"`.
        :param top_k: Optional per-run override of the maximum number of results.
        :param dql_params:
            Optional per-run override of the DQL parameters.
            If provided, fully replaces the init-time `dql_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents, one per Knowledge Graph entity (or facet value).
            - `meta`: Dictionary with the query `hits`, `results`, `kgversion` and `facet` flag.
        :raises ValueError: If `dql_params` contains `format`, `raw` or `size`, or if the API token cannot be
            resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
        """
        params = self._build_params(dql_params)
        self.warm_up()
        assert self._client is not None  # noqa: S101

        size = self.top_k if top_k is None else top_k
        response = self._client.dql(query, size=size, format="json", **params)
        return self._parse_response(response)

    @component.output_types(documents=list[Document], meta=dict[str, Any])
    async def run_async(
        self,
        query: str,
        top_k: int | None = None,
        dql_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Asynchronously run a DQL query against the Diffbot Knowledge Graph.

        :param query: A DQL query string, for example `type:Organization name:"Diffbot"`.
        :param top_k: Optional per-run override of the maximum number of results.
        :param dql_params:
            Optional per-run override of the DQL parameters.
            If provided, fully replaces the init-time `dql_params`.
        :returns: A dictionary with:
            - `documents`: List of Documents, one per Knowledge Graph entity (or facet value).
            - `meta`: Dictionary with the query `hits`, `results`, `kgversion` and `facet` flag.
        :raises ValueError: If `dql_params` contains `format`, `raw` or `size`, or if the API token cannot be
            resolved from the environment.
        :raises diffbot.APIError: If the Diffbot API request fails (`diffbot.AuthError` for authentication errors).
        """
        params = self._build_params(dql_params)
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101

        size = self.top_k if top_k is None else top_k
        response = await self._async_client.dql(query, size=size, format="json", **params)
        return self._parse_response(response)

    @staticmethod
    def _parse_response(response: dict[str, Any]) -> dict[str, Any]:
        """
        Convert a Diffbot DQL response to Haystack Documents and response metadata.

        :param response: Diffbot DQL response dictionary.
        :returns: Dictionary with `documents` and `meta` keys.
        """
        documents: list[Document] = []
        for item in response.get("data", []):
            if "entity" in item:
                entity = item["entity"]
                content = entity.get("description") or entity.get("summary") or entity.get("name", "")
                meta = {
                    "id": entity.get("id"),
                    "name": entity.get("name"),
                    "type": entity.get("type"),
                    "diffbot_uri": entity.get("diffbotUri"),
                    "entity": entity,
                }
                documents.append(Document(content=content, meta=meta, score=item.get("score")))
            else:
                # Facet queries return aggregated values instead of entities.
                documents.append(Document(content=str(item.get("value", "")), meta={"count": item.get("count")}))

        meta = {
            "hits": response.get("hits"),
            "results": response.get("results"),
            "kgversion": response.get("kgversion"),
            "facet": response.get("facet", False),
        }
        return {"documents": documents, "meta": meta}
