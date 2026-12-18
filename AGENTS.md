# Working in this repository

One plugin for Hermes Agent, `hermes-memory`, at the root of the repository: Hermes installs it with `hermes plugins install OWNER/REPO` and updates it with `hermes plugins update --yes`. The [README](README.md) describes it.

- This repository is public. Nothing private is tracked: no agent, person, account, channel or machine names, no phone numbers, no identifiers, no credentials, no captured conversations. Test fixtures are invented.
- The plugin stays at the root. Hermes updates only a plugin that is a whole repository; one installed from a folder of a repository is skipped by `hermes plugins update --yes`.
- `main` is what every installed copy runs after its next update. The kits that use it install it unpinned and Hermes updates it. Unfinished work stays on a branch.
- One feature, one plugin: this one holds `memory.py` and nothing that serves another purpose. A new feature is a new plugin in its own repository. The module has its own `register(ctx)`, is listed in `MODULES` in `__init__.py`, uses only Hermes's documented hooks and middleware and never patches Hermes.
- The module's docstring says what it does and why an agent needs it. One that works around Hermes says when it can go.
- The module has offline tests in `tests/`, with no network and no dependency but `numpy`: `uv run --no-project --with numpy python -B -m unittest discover -s tests`. They must pass before a commit. The tests cover our code only, never Hermes itself; the few Hermes modules ours import are stood in for.
- `check.py` is the self check of the installed plugin, with no network and no model call, exit 0 on success. Installers run it instead of keeping their own probe.
- A change in behavior bumps `version` in `plugin.yaml`.
- Never commit or push without the owner's approval.
