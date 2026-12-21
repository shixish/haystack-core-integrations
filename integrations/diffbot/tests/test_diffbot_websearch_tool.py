# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest
from haystack import Document
from haystack.utils import Secret

from haystack_integrations.tools.diffbot.websearch_tool import DiffbotWebSearchTool, _format_search_results


class TestFormatSearchResults:
    def test_format_search_results(self):
        documents = [
            Document(content="Example content", meta={"title": "Example Title", "url": "https://example.com"}),
            Document(content="  Other content  ", meta={"title": "Other Title", "url": "https://other.com"}),
        ]
        assert _format_search_results(documents) == (
            "- Example Title\n  URL: https://example.com\n  Example content\n"
            "- Other Title\n  URL: https://other.com\n  Other content"
        )

    def test_format_search_results_no_documents(self):
        assert _format_search_results([]) == "No results."


class TestDiffbotWebSearchTool:
    @pytest.fixture
    def search_response(self):
        return {
            "search_results": [
                {"title": "Example Title", "pageUrl": "https://example.com", "content": "Example content", "score": 0.9}
            ]
        }

    def test_init_default(self):
        tool = DiffbotWebSearchTool()

        assert tool.api_token is None
        assert tool.top_k is None
        assert tool.search_params is None
        assert tool.name == "web_search"
        assert tool.parameters["required"] == ["query"]
        # unset parameters fall back to the component defaults
        assert tool._component.top_k == 10
        assert tool._component.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")

    def test_init_with_params(self):
        tool = DiffbotWebSearchTool(
            api_token=Secret.from_token("custom-key"),
            top_k=5,
            search_params={"snippet_length": "long"},
            name="custom_search",
            description="Custom description.",
        )

        assert tool.name == "custom_search"
        assert tool.description == "Custom description."
        assert tool._component.api_token == Secret.from_token("custom-key")
        assert tool._component.top_k == 5
        assert tool._component.search_params == {"snippet_length": "long"}

    def test_to_dict_and_from_dict(self):
        tool = DiffbotWebSearchTool(
            api_token=Secret.from_env_var("DIFFBOT_API_TOKEN"),
            top_k=5,
            search_params={"snippet_length": "long"},
            name="custom_search",
            description="Custom description.",
        )
        data = tool.to_dict()

        assert data == {
            "type": "haystack_integrations.tools.diffbot.websearch_tool.DiffbotWebSearchTool",
            "data": {
                "api_token": {"env_vars": ["DIFFBOT_API_TOKEN"], "strict": True, "type": "env_var"},
                "top_k": 5,
                "search_params": {"snippet_length": "long"},
                "name": "custom_search",
                "description": "Custom description.",
            },
        }

        restored = DiffbotWebSearchTool.from_dict(data)
        assert restored.api_token == Secret.from_env_var("DIFFBOT_API_TOKEN")
        assert restored.top_k == 5
        assert restored.search_params == {"snippet_length": "long"}
        assert restored.name == "custom_search"
        assert restored.description == "Custom description."

    def test_invoke(self, search_response):
        tool = DiffbotWebSearchTool(api_token=Secret.from_token("test-key"), top_k=5)
        mock_client = MagicMock()
        mock_client.web_search.return_value = search_response
        tool._component._client = mock_client

        result = tool.invoke(query="test query")

        assert result["documents"][0].content == "Example content"
        mock_client.web_search.assert_called_once_with("test query", num_results=5)

        message = tool.outputs_to_string["handler"](result[tool.outputs_to_string["source"]])
        assert message == "- Example Title\n  URL: https://example.com\n  Example content"
