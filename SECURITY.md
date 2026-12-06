# Security Policy

## Reporting a vulnerability

Please report security issues **privately** through GitHub's private vulnerability reporting:
[Report a vulnerability](https://github.com/yannistze/modern_greek_data_pipeline/security/advisories/new)
(Security tab, then "Report a vulnerability"). Please do not open a public issue for security problems.

Include what you found, how to reproduce it, and the affected files or services. I aim to acknowledge reports
within a few days. This is a research project maintained by one person, so fixes are best effort.

Only the current `main` branch is supported.

## Scope

In scope: vulnerabilities in the code and configuration in this repository.

Out of scope: copyright or takedown requests about the corpus and tokenizers. They are published separately on the
Hugging Face Hub (see the README) and are handled there, by opening a discussion in the relevant repository's
Community tab.

## Deployment note

The Docker Compose stack is designed for **local development on a trusted machine**. By default:

- services publish their ports on all network interfaces (no `127.0.0.1` binding),
- Jupyter runs without a token, and
- the Airflow database uses stock default credentials.

Do not run it on an untrusted or shared network, or expose its ports to the internet, without first binding the ports to
localhost or putting a firewall in front, enabling authentication, and replacing the default credentials. Copy
`.env.example` to `.env` and set your own secrets; never commit `.env`.
