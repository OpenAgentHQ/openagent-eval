# OpenAI-compatible servers

Use `openai_compatible` for a server that accepts Chat Completions. Install
`pip install 'openagent-eval[providers]'` and replace the `llm` section
of your evaluation config. For a local vLLM server without authentication:

```yaml
llm:
  provider: openai_compatible
  model: my-model
  base_url: http://localhost:8000/v1
```

Replace `my-model` with the exact ID served by your endpoint. The client
adds `/chat/completions`, so include the API version in the root only once.
A 404 can mean a wrong path or a model alias the server does not recognize.

Omit `api_key` to send no authorization header. If a local server requires
a placeholder, set `api_key: EMPTY`. The provider never borrows
`OPENAI_API_KEY`. Do not put credentials in the URL.

## Switching to a hosted server

Use HTTPS and a separate key for that server. For example, to configure
Deftrouter in Python without changing the OpenAI credentials used by other runs:

```python
import os

from openagent_eval.config.models import LLMConfig
from openagent_eval.providers.factory import get_llm_provider

config = LLMConfig(
    provider="openai_compatible",
    base_url="https://api.deftrouter.com/v1",
    model="google-gemini-3-5-flash-lite",
    api_key=os.environ["DEFTROUTER_API_KEY"],
)
provider = get_llm_provider(config)
```

Constructing the provider sends no prompts. Running an evaluation sends
the prompts to the selected server and may incur charges. To return to
local inference, restore the local model and URL and remove the hosted key.

If a server omits `usage`, reported token counts are zero. This means
usage is unknown and does not establish that the request was free.
