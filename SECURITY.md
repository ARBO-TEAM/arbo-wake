# Security Policy

## Reporting a Vulnerability

If you discover a security or privacy issue in this repository, the Python runtime bundle, or the browser demo, please do not open a public issue with exploit details.

Instead, report it privately via:

- GitHub **Security Advisories** ("Report a vulnerability" in the repository Security tab), or
- Email: **`<security-email@example.com>`** (replace with the active `arbo-team` security contact before publishing).

Include a clear description, affected file or version, and steps to reproduce. Maintainers will acknowledge the report and coordinate a fix before public disclosure.

## Audio Privacy

- **Browser demo (`web/`):** Runs 100% locally in the user's browser via ONNX Runtime Web. Microphone audio is processed in memory and never uploaded to any server or third-party service.
- **Local Python bundle (`hai_arbo_bundle/`):** Inference runs offline on your machine. Recorded clips are saved only to local `recordings/` directories when you explicitly run the listener or `record_clips.py`, and those folders are ignored by `.gitignore`.
- **Contributions:** Never attach private or third-party voice recordings to public issues, pull requests, or commits without explicit consent.

## Supported Versions

Only the latest commit on `main` and the most recent tagged release receive security updates.
