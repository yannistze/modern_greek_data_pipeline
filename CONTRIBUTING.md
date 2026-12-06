# Contributing

This repository is the code for a research project (a Modern Greek text corpus and tokenizers). Thank you for your
interest.

## What is welcome

- **Issues:** bug reports and questions are welcome. Please describe what you ran, what you expected and what
  happened.
- **Pull requests:** for now, pull requests can only be opened by repository collaborators. If you have a fix or an
  improvement, please open an issue describing it first.
- **Security problems:** do not open an issue. See [SECURITY.md](SECURITY.md).

## Data and takedown requests

The corpus and tokenizers are not in this repository. They are published on the Hugging Face Hub with gated,
research-only access (see the README). Takedown requests go to the Community tab of the relevant Hub repository.

## Development

- Python 3.13, managed with [uv](https://docs.astral.sh/uv/) (see the README for each project's setup).
- Format and lint with `ruff`. The repository uses [pre-commit](https://pre-commit.com/) (including `nbstripout`,
  which keeps notebook outputs out of commits). Run `pre-commit install` once.
- Never commit `.env`, tokens, scraped or corpus text, or notebook outputs.
- Pull requests are squash-merged, so keep each one focused on one change.

## License

By contributing you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
