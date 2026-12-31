# Amazon Bedrock

Use the Bedrock Runtime [Converse API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html)
to evaluate a model with your existing AWS credentials. Only select this
provider for datasets you can send to AWS. Model calls incur charges.

## Install and configure

```bash
pip install "openagent-eval[bedrock]"
export AWS_REGION=us-east-1
```

The provider signs requests with the [Boto3 credential chain](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html).
Use a workload role or set `AWS_PROFILE` to an existing profile. For an IAM
Identity Center profile, sign in with `aws sso login --profile PROFILE`
before running the evaluation. Environment credentials can take precedence
over profile credentials. Leave `llm.api_key` unset. The provider uses SigV4
even if the environment contains a Bedrock bearer token.

Set `AWS_REGION` to select the source region. Otherwise Boto3 uses
`AWS_DEFAULT_REGION` or the region in the active profile. The SDK selects
the regional Runtime endpoint. Custom endpoint overrides are ignored.

## Run an evaluation

Save a synthetic item in `questions.json`.

```json
[{"question": "Reply with the single word PONG.", "ground_truth": "PONG"}]
```

Save this as `config.yaml`, or choose **Amazon Bedrock** in
`oaeval init --interactive`. Use the complete model ID or inference profile
your account can invoke. The example uses a US cross-Region profile, so AWS
may route the request to another US region.

```yaml
dataset:
  path: questions.json
llm:
  provider: bedrock
  model: "us.amazon.nova-lite-v1:0"
  max_tokens: 128
retriever:
  provider: mock
metrics:
  generation: [exact_match]
  cost: [token_count]
report:
  output: json
  output_dir: ./reports
```

```bash
oaeval doctor
oaeval run config.yaml --dry-run
oaeval run config.yaml
```

The first two commands check local configuration. The last sends a prompt
to Bedrock. Grant `bedrock:InvokeModel` for the selected model or profile
and its required resources. No model listing permission is needed.
Only set `temperature` for models that support it. Converse accepts
values from 0 to 1 in both the configuration file and the Python SDK.
A truncated or filtered answer fails the item so the
evaluator cannot score partial text as a complete answer.

## Python

```python
import asyncio

from openagent_eval.providers.llm import Bedrock

llm = Bedrock(model="us.amazon.nova-lite-v1:0", max_tokens=128)
result = asyncio.run(llm.generate_with_usage("Reply with the single word PONG."))
print(result.content, result.usage.total_tokens)
```

Generation uses the token counts returned by Converse. The evaluator
scores the assistant's answer without any separate reasoning blocks.
Incomplete answers and unsupported output blocks fail the item.

The SDK waits up to 300 seconds for a read, matching the default
evaluation item timeout. The item timeout covers retrieval and generation
together. Changing it does not change the SDK read timeout. The SDK makes
one attempt per call. The evaluator can retry transient failures and
waits up to 60 seconds when Bedrock asks it to delay a retry. A repeated
request can incur another charge.

The `get_token_count` helper estimates standalone text locally. There is no
built-in Bedrock price table. The streaming interface returns the complete
answer in one chunk. To use an OpenAI-compatible Bedrock endpoint instead,
keep the existing [OpenAI provider](openai.md).
