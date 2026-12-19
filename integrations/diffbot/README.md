# diffbot-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/diffbot-haystack.svg)](https://pypi.org/project/diffbot-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/diffbot-haystack.svg)](https://pypi.org/project/diffbot-haystack)

- [Integration page](https://haystack.deepset.ai/integrations/diffbot)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/diffbot/CHANGELOG.md)

## Installation

```sh
pip install diffbot-haystack
```

A free Diffbot token is available at https://app.diffbot.com/get-started. See the [Diffbot docs](https://docs.diffbot.com) for API details.

```sh
export DIFFBOT_API_TOKEN="YOUR_DIFFBOT_TOKEN"
```

## Usage

### Web search

```python
from haystack_integrations.components.websearch.diffbot import DiffbotWebSearch

result = DiffbotWebSearch(top_k=5).run(query="What is Haystack by deepset?")
print(result["documents"], result["links"])
```

### Extract

```python
from haystack_integrations.components.fetchers.diffbot import DiffbotExtractor

result = DiffbotExtractor().run(urls=["https://www.diffbot.com"])
print(result["documents"][0].content)
```

### Knowledge Graph (DQL)

```python
from haystack_integrations.components.retrievers.diffbot import DiffbotKnowledgeGraphRetriever

result = DiffbotKnowledgeGraphRetriever(top_k=3).run(query='type:Organization name:"Diffbot"')
print(result["documents"])
```

### Web search tool

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack_integrations.tools.diffbot import DiffbotWebSearchTool

agent = Agent(chat_generator=OpenAIChatGenerator(model="gpt-5-mini"), tools=[DiffbotWebSearchTool(top_k=5)])
```

---

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

To run integration tests locally, you need to export the `DIFFBOT_API_TOKEN` environment variable.
