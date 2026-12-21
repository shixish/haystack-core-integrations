# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from diffbot import APIError, AuthError
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.websearch.diffbot import DiffbotWebSearch

MODULE = "haystack_integrations.components.websearch.diffbot.diffbot_websearch"

SEARCH_RESPONSE = {
    "query": ["q"],
    "search_results": [
        {"score": 0.9, "pageUrl": "https://a.com", "title": "A", "content": "Content A", "date": "2025-01-01"},
        {"score": 0.5, "pageUrl": "", "title": "B", "content": "Content B", "date": None},
    ],
}


class TestDiffbotWebSearch:
    def test_init_default(self):
        ws = DiffbotWebSearch()
        assert ws.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert ws.top_k == 10
        assert ws.search_params is None
        assert ws._client is None
        assert ws._async_client is None

    def test_init_with_params(self):
        ws = DiffbotWebSearch(
            api_token=Secret.from_token("test-key"), top_k=3, search_params={"snippet_length": "long"}
        )
        assert ws.api_token == Secret.from_token("test-key")
        assert ws.top_k == 3
        assert ws.search_params == {"snippet_length": "long"}

    def test_to_dict(self):
        ws = DiffbotWebSearch(top_k=3, search_params={"snippet_length": "long"})
        assert component_to_dict(ws, "ws") == {
            "type": "haystack_integrations.components.websearch.diffbot.diffbot_websearch.DiffbotWebSearch",
            "init_parameters": {
                "api_token": {"env_vars": ["DIFFBOT_API_TOKEN"], "strict": True, "type": "env_var"},
                "top_k": 3,
                "search_params": {"snippet_length": "long"},
            },
        }

    def test_from_dict(self):
        ws = DiffbotWebSearch(top_k=3, search_params={"snippet_length": "long"})
        restored = component_from_dict(DiffbotWebSearch, component_to_dict(ws, "ws"), "ws")
        assert restored.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert restored.top_k == 3
        assert restored.search_params == {"snippet_length": "long"}

    def test_warm_up_without_token_raises(self, monkeypatch):
        monkeypatch.delenv("DIFFBOT_API_TOKEN", raising=False)
        with pytest.raises(ValueError, match="DIFFBOT_API_TOKEN"):
            DiffbotWebSearch().warm_up()

    def test_warm_up_and_close(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"))
        ws.close()  # safe before warm_up
        with patch(f"{MODULE}.Diffbot") as mock_cls:
            ws.warm_up()
            ws.warm_up()
            mock_cls.assert_called_once_with(token="test-key")
            client = ws._client
            ws.close()
            client.close.assert_called_once()
            assert ws._client is None
            ws.warm_up()
            assert mock_cls.call_count == 2

    @pytest.mark.asyncio
    async def test_warm_up_async_and_close_async(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"))
        await ws.close_async()  # safe before warm_up
        with patch(f"{MODULE}.DiffbotAsync") as mock_cls:
            mock_cls.return_value.close = AsyncMock()
            await ws.warm_up_async()
            await ws.warm_up_async()
            mock_cls.assert_called_once_with(token="test-key")
            client = ws._async_client
            await ws.close_async()
            client.close.assert_awaited_once()
            assert ws._async_client is None

    def test_run(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"), top_k=2)
        ws._client = MagicMock()
        ws._client.web_search.return_value = SEARCH_RESPONSE

        result = ws.run(query="q")

        assert result["documents"] == [
            Document(
                content="Content A",
                meta={"title": "A", "url": "https://a.com", "date": "2025-01-01"},
                score=0.9,
            ),
            Document(content="Content B", meta={"title": "B", "url": "", "date": None}, score=0.5),
        ]
        # documents without a URL are left out of the links
        assert result["links"] == ["https://a.com"]
        ws._client.web_search.assert_called_once_with("q", num_results=2)

    def test_run_empty(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"))
        ws._client = MagicMock()
        ws._client.web_search.return_value = {"search_results": []}
        assert ws.run(query="q") == {"documents": [], "links": []}

    @pytest.mark.parametrize(
        "init_params, run_params, expected",
        [
            ({"top_k": 4}, None, {"num_results": 4}),
            ({"top_k": 4, "search_params": {"num_results": 7}}, None, {"num_results": 7}),
            ({"top_k": None}, None, {}),
            (
                {"top_k": 4, "search_params": {"snippet_length": "short"}},
                {"snippet_length": "full"},
                {"snippet_length": "full", "num_results": 4},
            ),
        ],
    )
    def test_run_params(self, init_params, run_params, expected):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"), **init_params)
        ws._client = MagicMock()
        ws._client.web_search.return_value = {"search_results": []}
        ws.run(query="q", search_params=run_params)
        ws._client.web_search.assert_called_once_with("q", **expected)

    def test_run_error_propagates(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"))
        ws._client = MagicMock()
        ws._client.web_search.side_effect = AuthError(401, "bad token")
        with pytest.raises(AuthError):
            ws.run(query="q")

    @pytest.mark.asyncio
    async def test_run_async(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"), top_k=2)
        ws._async_client = MagicMock()
        ws._async_client.web_search = AsyncMock(return_value=SEARCH_RESPONSE)

        result = await ws.run_async(query="q", search_params={"snippet_length": "short"})

        assert len(result["documents"]) == 2
        assert result["links"] == ["https://a.com"]
        ws._async_client.web_search.assert_awaited_once_with("q", snippet_length="short", num_results=2)

    @pytest.mark.asyncio
    async def test_run_async_error_propagates(self):
        ws = DiffbotWebSearch(api_token=Secret.from_token("test-key"))
        ws._async_client = MagicMock()
        ws._async_client.web_search = AsyncMock(side_effect=APIError(500, "boom"))
        with pytest.raises(APIError):
            await ws.run_async(query="q")


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("DIFFBOT_API_TOKEN"), reason="Export DIFFBOT_API_TOKEN to run integration tests."
)
class TestDiffbotWebSearchIntegration:
    def test_run(self):
        ws = DiffbotWebSearch(top_k=3)
        try:
            result = ws.run(query="What is Haystack by deepset?")
        finally:
            ws.close()
        assert result["documents"]
        assert len(result["documents"]) == len(result["links"])

    @pytest.mark.asyncio
    async def test_run_async(self):
        ws = DiffbotWebSearch(top_k=3)
        try:
            result = await ws.run_async(query="What is Haystack by deepset?")
        finally:
            await ws.close_async()
        assert result["documents"]
