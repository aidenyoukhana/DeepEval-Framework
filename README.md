# DeepEval Testing Framework

A Python testing framework built using DeepEval for evaluating large language models (LLMs).

## Features

- Custom evaluators for LLM testing
- Comprehensive test suite
- CI/CD integration with GitHub Actions

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd DeepEval-Framework
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

### Azure OpenAI Setup

This project is configured to use Azure OpenAI for LLM evaluations. To set up Azure OpenAI with DeepEval:

```bash
deepeval set-azure-openai \
  --openai-endpoint=https://your-resource.openai.azure.com/ \
  --openai-api-key=your-azure-openai-api-key \
  --openai-model-name=gpt-4o \
  --deployment-name=your-deployment-name \
  --openai-api-version=2024-12-01-preview \
  --save=dotenv:.env.local
```

Replace the following placeholders:
- `your-resource` - Your Azure resource name
- `your-azure-openai-api-key` - Your Azure OpenAI API key
- `your-deployment-name` - Your Azure OpenAI deployment name (e.g., `gpt-4o`)

The `--save=dotenv:.env.local` flag saves these settings to `.env.local`, which is git-ignored for security.

## Usage

### Running Tests with DeepEval CLI (Recommended)

Run tests and automatically log results to Confident AI dashboard:

```bash
deepeval test run test/test_evaluator.py -v
```

This command:
- Runs your tests using DeepEval's test runner
- Sends results to the Confident AI cloud platform
- Provides a link to view detailed results in the dashboard

### Running Tests with Pytest

Alternatively, you can run tests using pytest directly:

```bash
python -m pytest test/
```

### Logging into Confident AI

To enable dashboard logging, first login to Confident AI:

```bash
deepeval login
```

Follow the prompts to create an account or sign in, then paste your API key. Your evaluation results will automatically be logged and viewable at https://app.confident-ai.com

### Creating Evaluators

See the `evaluate/` folder for example evaluators.

## Project Structure

- `evaluate/`: Contains custom evaluators
- `test/`: Contains test cases
- `.github/workflows/`: CI/CD workflows

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## License

MIT License