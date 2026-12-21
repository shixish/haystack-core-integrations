# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from diffbot import AuthError, ExtractionError
from haystack import Document
from haystack.core.serialization import component_from_dict, component_to_dict
from haystack.utils import Secret

from haystack_integrations.components.fetchers.diffbot import DiffbotExtractor

MODULE = "haystack_integrations.components.fetchers.diffbot.diffbot_extractor"


def _response(url, content="Page content"):
    obj = {"type": "article", "title": f"T {url}", "pageUrl": url, "content": content, "diffbotUri": "u"}
    return {"objects": [obj]}


class TestDiffbotExtractor:
    def test_init_default(self):
        ex = DiffbotExtractor()
        assert ex.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert ex.api == "analyze"
        assert ex.output_format == "markdown"
        assert ex.extract_params is None
        assert ex._client is None
        assert ex._async_client is None

    def test_to_dict_and_from_dict(self):
        ex = DiffbotExtractor(api="article", output_format="json", extract_params={"timeout": 60000})
        data = component_to_dict(ex, "ex")
        assert data == {
            "type": "haystack_integrations.components.fetchers.diffbot.diffbot_extractor.DiffbotExtractor",
            "init_parameters": {
                "api_token": {"env_vars": ["DIFFBOT_API_TOKEN"], "strict": True, "type": "env_var"},
                "api": "article",
                "output_format": "json",
                "extract_params": {"timeout": 60000},
            },
        }
        restored = component_from_dict(DiffbotExtractor, data, "ex")
        assert restored.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert restored.api == "article"
        assert restored.output_format == "json"
        assert restored.extract_params == {"timeout": 60000}

    def test_warm_up_without_token_raises(self, monkeypatch):
        monkeypatch.delenv("DIFFBOT_API_TOKEN", raising=False)
        with pytest.raises(ValueError, match="DIFFBOT_API_TOKEN"):
            DiffbotExtractor().warm_up()

    def test_warm_up_and_close(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        ex.close()  # safe before warm_up
        with patch(f"{MODULE}.Diffbot") as mock_cls:
            ex.warm_up()
            ex.warm_up()
            mock_cls.assert_called_once_with(token="test-key")
            client = ex._client
            ex.close()
            client.close.assert_called_once()
            assert ex._client is None

    @pytest.mark.asyncio
    async def test_warm_up_async_and_close_async(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        await ex.close_async()  # safe before warm_up
        with patch(f"{MODULE}.DiffbotAsync") as mock_cls:
            mock_cls.return_value.close = AsyncMock()
            await ex.warm_up_async()
            await ex.warm_up_async()
            mock_cls.assert_called_once_with(token="test-key")
            client = ex._async_client
            await ex.close_async()
            client.close.assert_awaited_once()
            assert ex._async_client is None

    def test_run_markdown(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"), extract_params={"timeout": 60000})
        ex._client = MagicMock()
        ex._client.extract.return_value = _response("https://a")

        result = ex.run(urls=["https://a"])

        assert result["documents"] == [
            Document(
                content="Page content",
                meta={"url": "https://a", "title": "T https://a", "type": "article", "diffbot_uri": "u"},
            )
        ]
        assert result["meta"] == {"failed_results": []}
        ex._client.extract.assert_called_once_with("https://a", "analyze", fmt="markdown", timeout=60000)

    def test_run_json_text_fallback_and_missing_page_url(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"), api="article", output_format="json")
        ex._client = MagicMock()
        ex._client.extract.return_value = {"objects": [{"type": "article", "text": "Plain text"}]}

        result = ex.run(urls=["https://a"])

        assert result["documents"][0].content == "Plain text"
        assert result["documents"][0].meta["url"] == "https://a"
        ex._client.extract.assert_called_once_with("https://a", "article", fmt="json")

    def test_run_params_override(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"), extract_params={"timeout": 1})
        ex._client = MagicMock()
        ex._client.extract.return_value = {"objects": []}
        assert ex.run(urls=["https://a"], extract_params={"max_pages": 2})["documents"] == []
        ex._client.extract.assert_called_once_with("https://a", "analyze", fmt="markdown", max_pages=2)

    def test_run_keeps_order_and_reports_failures(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        ex._client = MagicMock()
        ex._client.extract.side_effect = [
            _response("https://a"),
            ExtractionError(500, "boom"),
            _response("https://c"),
        ]

        result = ex.run(urls=["https://a", "https://b", "https://c"])

        assert [d.meta["url"] for d in result["documents"]] == ["https://a", "https://c"]
        assert result["meta"]["failed_results"] == [{"url": "https://b", "error_code": 500, "error": "boom"}]

    @pytest.mark.parametrize("error", [AuthError(401, "bad token"), RuntimeError("network down")])
    def test_run_other_errors_propagate(self, error):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        ex._client = MagicMock()
        ex._client.extract.side_effect = error
        with pytest.raises(type(error)):
            ex.run(urls=["https://a"])

    @pytest.mark.asyncio
    async def test_run_async_keeps_order_and_reports_failures(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        ex._async_client = MagicMock()

        async def fake_extract(url, _api, **_kwargs):
            if url == "https://b":
                raise ExtractionError(500, "boom")
            return _response(url)

        ex._async_client.extract = AsyncMock(side_effect=fake_extract)

        result = await ex.run_async(urls=["https://a", "https://b", "https://c"])

        assert [d.meta["url"] for d in result["documents"]] == ["https://a", "https://c"]
        assert result["meta"]["failed_results"] == [{"url": "https://b", "error_code": 500, "error": "boom"}]
        ex._async_client.extract.assert_any_await("https://a", "analyze", fmt="markdown")

    @pytest.mark.asyncio
    async def test_run_async_auth_error_propagates(self):
        ex = DiffbotExtractor(api_token=Secret.from_token("test-key"))
        ex._async_client = MagicMock()
        ex._async_client.extract = AsyncMock(side_effect=AuthError(401, "bad token"))
        with pytest.raises(AuthError):
            await ex.run_async(urls=["https://a"])


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("DIFFBOT_API_TOKEN"), reason="Export DIFFBOT_API_TOKEN to run integration tests."
)
class TestDiffbotExtractorIntegration:
    def test_run(self):
        ex = DiffbotExtractor()
        try:
            result = ex.run(urls=["https://www.diffbot.com"])
        finally:
            ex.close()
        assert result["documents"]
        assert result["documents"][0].content

    @pytest.mark.asyncio
    async def test_run_async(self):
        ex = DiffbotExtractor()
        try:
            result = await ex.run_async(urls=["https://www.diffbot.com"])
        finally:
            await ex.close_async()
        assert result["documents"]
