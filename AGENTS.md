# Repository Guidelines

## Project Structure

- `app/` contains the Python 3.12+ MJPEG service. `source/` ingests MJPEG and NanoKVM streams, `detection/` handles OCR and deduplication, and `processing/` coordinates work with `llm/`, `storage/`, and the FastAPI routes in `api/`.
- `src/core/` holds the C++20 desktop session and API logic. `src/win/` contains the Windows implementation, and `resources/` holds its manifest and dialog resources.
- `tests/` holds both suites. `tools/mock_server.py` provides a local endpoint for desktop verification. Runtime defaults and the two system prompts live at the repository root.

## Build and Development

- Create and activate a Python 3.12+ virtual environment, then run `python -m pip install -e ".[dev]"` to install the service and test dependencies.
- Copy `.env.example` to `.env` and configure your stream, LLM endpoint, and tokens. Run `python -m app.main` for native development. Install Tesseract and its English language data for native hybrid OCR.
- Run `docker compose build` to build the service image or `docker compose up --build` to build and start it.
- From a Visual Studio 2022 x64 Native Tools prompt, run `cmake --preset x64-release` to configure the desktop app and `cmake --build --preset x64-release` to compile it.

## Coding Style

Use four spaces for indentation. Follow existing Python conventions with `snake_case` functions and modules, `PascalCase` classes, and type annotations on public interfaces. In C++, use `snake_case` for filenames and functions and `PascalCase` for types. Match surrounding formatting.

## Testing

Run `python -m pytest -m "not integration"` for Python unit and mocked integration tests. Use `test_*.py` files and descriptive `test_*` functions. Live tests require `LIVE_INTEGRATION=1` and an LLM API key. Run `ctest --preset x64-release` for the Windows C++ suite after building. Cover changed behavior with focused tests where practical. The repository sets no numeric coverage threshold.

## Commits and Pull Requests

Use short, imperative commit subjects such as “Show work for math questions.” In pull requests, describe the behavior change, list the checks you ran, link related issues when available, and include screenshots for visible desktop UI changes. Keep `.env`, credentials, and captured user data out of commits.
