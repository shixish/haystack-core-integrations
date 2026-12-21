# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from diffbot import APIError
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.retrievers.diffbot import DiffbotKnowledgeGraphRetriever

MODULE = "haystack_integrations.components.retrievers.diffbot.diffbot_knowledge_graph_retriever"

ENTITY = {"id": "E1", "name": "Diffbot", "type": "Organization", "diffbotUri": "https://diffbot.com/entity/E1"}

DQL_RESPONSE = {
    "hits": 42,
    "results": 3,
    "kgversion": "v1",
    "data": [
        {"score": 1.5, "entity": {**ENTITY, "description": "Desc", "summary": "Sum"}},
        {"score": 1.0, "entity": {**ENTITY, "summary": "Sum"}},
        {"score": 0.5, "entity": ENTITY},
    ],
}


class TestDiffbotKnowledgeGraphRetriever:
    def test_init_default(self):
        r = DiffbotKnowledgeGraphRetriever()
        assert r.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert r.top_k == 10
        assert r.dql_params is None
        assert r._client is None
        assert r._async_client is None

    def test_to_dict_and_from_dict(self):
        r = DiffbotKnowledgeGraphRetriever(top_k=3, dql_params={"type": "text"})
        data = component_to_dict(r, "r")
        assert data == {
            "type": f"{MODULE}.DiffbotKnowledgeGraphRetriever",
            "init_parameters": {
                "api_token": {"env_vars": ["DIFFBOT_API_TOKEN"], "strict": True, "type": "env_var"},
                "top_k": 3,
                "dql_params": {"type": "text"},
            },
        }
        restored = component_from_dict(DiffbotKnowledgeGraphRetriever, data, "r")
        assert restored.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert restored.top_k == 3
        assert restored.dql_params == {"type": "text"}

    @pytest.mark.parametrize("params", [{"format": "csv"}, {"raw": True}, {"size": 5}])
    def test_reserved_params_rejected(self, params):
        with pytest.raises(ValueError, match="must not contain"):
            DiffbotKnowledgeGraphRetriever(dql_params=params)

    def test_reserved_params_rejected_at_run_time(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        r._client = MagicMock()
        with pytest.raises(ValueError, match="must not contain"):
            r.run(query="q", dql_params={"format": "csv"})
        r._client.dql.assert_not_called()

    def test_warm_up_without_token_raises(self, monkeypatch):
        monkeypatch.delenv("DIFFBOT_API_TOKEN", raising=False)
        with pytest.raises(ValueError, match="DIFFBOT_API_TOKEN"):
            DiffbotKnowledgeGraphRetriever().warm_up()

    def test_warm_up_and_close(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        r.close()  # safe before warm_up
        with patch(f"{MODULE}.Diffbot") as mock_cls:
            r.warm_up()
            r.warm_up()
            mock_cls.assert_called_once_with(token="test-key")
            client = r._client
            r.close()
            client.close.assert_called_once()
            assert r._client is None

    @pytest.mark.asyncio
    async def test_warm_up_async_and_close_async(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        await r.close_async()  # safe before warm_up
        with patch(f"{MODULE}.DiffbotAsync") as mock_cls:
            mock_cls.return_value.close = AsyncMock()
            await r.warm_up_async()
            await r.warm_up_async()
            mock_cls.assert_called_once_with(token="test-key")
            client = r._async_client
            await r.close_async()
            client.close.assert_awaited_once()
            assert r._async_client is None

    def test_run_entities(self):
        r = DiffbotKnowledgeGraphRetriever(
            api_token=Secret.from_token("test-key"), top_k=3, dql_params={"type": "text"}
        )
        r._client = MagicMock()
        r._client.dql.return_value = DQL_RESPONSE

        result = r.run(query='type:Organization name:"Diffbot"')

        docs = result["documents"]
        # content precedence: description > summary > name
        assert [d.content for d in docs] == ["Desc", "Sum", "Diffbot"]
        assert [d.score for d in docs] == [1.5, 1.0, 0.5]
        assert docs[2].meta == {
            "id": "E1",
            "name": "Diffbot",
            "type": "Organization",
            "diffbot_uri": "https://diffbot.com/entity/E1",
            "entity": ENTITY,
        }
        assert result["meta"] == {"hits": 42, "results": 3, "kgversion": "v1", "facet": False}
        r._client.dql.assert_called_once_with('type:Organization name:"Diffbot"', size=3, format="json", type="text")

    def test_run_facet_items(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        r._client = MagicMock()
        r._client.dql.return_value = {"facet": True, "data": [{"value": "US", "count": 7}]}

        result = r.run(query="type:Organization facet:location.country.name")

        assert result["documents"] == [Document(content="US", meta={"count": 7})]
        assert result["meta"]["facet"] is True

    def test_run_overrides(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"), dql_params={"type": "text"})
        r._client = MagicMock()
        r._client.dql.return_value = {"data": []}

        result = r.run(query="q", top_k=1, dql_params={"from_": 5})

        assert result["documents"] == []
        r._client.dql.assert_called_once_with("q", size=1, format="json", from_=5)

    def test_run_error_propagates(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        r._client = MagicMock()
        r._client.dql.side_effect = APIError(500, "boom")
        with pytest.raises(APIError):
            r.run(query="q")

    @pytest.mark.asyncio
    async def test_run_async(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"), top_k=3)
        r._async_client = MagicMock()
        r._async_client.dql = AsyncMock(return_value=DQL_RESPONSE)

        result = await r.run_async(query="q", top_k=2)

        assert len(result["documents"]) == 3
        assert result["meta"]["hits"] == 42
        r._async_client.dql.assert_awaited_once_with("q", size=2, format="json")

    @pytest.mark.asyncio
    async def test_run_async_error_propagates(self):
        r = DiffbotKnowledgeGraphRetriever(api_token=Secret.from_token("test-key"))
        r._async_client = MagicMock()
        r._async_client.dql = AsyncMock(side_effect=APIError(500, "boom"))
        with pytest.raises(APIError):
            await r.run_async(query="q")


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("DIFFBOT_API_TOKEN"), reason="Export DIFFBOT_API_TOKEN to run integration tests."
)
class TestDiffbotKnowledgeGraphRetrieverIntegration:
    def test_run(self):
        r = DiffbotKnowledgeGraphRetriever(top_k=1)
        try:
            result = r.run(query='type:Organization name:"Diffbot"')
        finally:
            r.close()
        assert len(result["documents"]) == 1
        assert result["documents"][0].meta["entity"]
