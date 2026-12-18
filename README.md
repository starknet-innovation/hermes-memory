# Hermes memory

One plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent), `hermes-memory`: a memory for an agent: what was said, shown and sent comes back when it bears on the current message, recent things first among equals, with the place of the original file so the agent can open it again. It works for any agent Hermes runs, one memory per profile. Hermes's code is untouched: the plugin uses its documented plugin interfaces. It does one thing; our other plugins are separate repositories, so an agent takes only the ones it needs.

## What it does

A Hermes memory provider, selected in an assistant's settings by the plugin's name (`memory.provider: hermes-memory`). It has no tools and makes no model call.

- **What it keeps.** After each turn, what the person wrote, what the assistant answered and what Hermes's own reading tools returned, cut into pieces of a sentence or two. Each piece gets a vector from an embeddings service and both go into one SQLite file in the assistant's own Hermes folder (`memory/pieces.db`). No other assistant's file is ever opened.
- **What comes back.** Before each reply, the pieces closest in meaning to the current message, as dated quotes with who wrote them. Among pieces equally close the recent one is ahead, and an old one never weighs less than nine tenths of a new one, so nothing fades away. No language is named anywhere: the model that makes the vectors works across languages.
- **Files received.** Hermes itself keeps every file an assistant is sent, for good, in the profile's `cache/documents/native-inputs`. The memory copies nothing: the piece names that place, so the assistant can open the original again or send it back.
- **Files sent.** A file sent from a place that changes or is emptied (the workspace, the audio cache) gets a copy under its checksum in `cache/documents/sent`. A later version never replaces it.
- **The service.** Any embeddings service in the OpenAI format; by default `bge-m3` at `http://127.0.0.1:8080/v1`, which the machine itself is expected to run. Only `https`, or `http` on the machine itself, is accepted. When the service is away the assistant answers without recall, and what was said is kept and gets its vectors later.
- **Settings.** Optional, in `memory.json` in the assistant's Hermes folder; [`memory.py`](memory.py) lists them.
- **Needs** `numpy` in Hermes's environment (Hermes's `audio-io` extra brings it). Without it the plugin still loads and the assistant answers without recall.

[`history.py`](history.py) is a command, not part of the plugin Hermes loads: it gives an assistant's memory the conversations and files Hermes already holds for it.

## Install

The repository is the plugin, so Hermes installs it from the repository itself:

```sh
hermes plugins install starknet-innovation/hermes-memory --enable
```

Remove it with `hermes plugins remove hermes-memory`. On a Hermes with several profiles, each profile lists the plugin in its own `plugins.enabled`.

The plugin carries a self check that needs no network and no model. Run it on the interpreter Hermes runs on, after installing:

```sh
python ~/.hermes/plugins/hermes-memory/check.py --source /path/to/hermes-agent
```

It exits 0 when this Hermes knows everything the plugin asks for. `--source` is only needed when Hermes's modules are not already importable.

## Update

```sh
hermes plugins update --yes
```

That pulls the tip of `main`, which is always the version to run. Keep the plugin at the root of its repository: `hermes plugins update --yes` skips a plugin that was installed from a folder of a repository. Hermes loads plugins when its process starts: a gateway that is already running needs a restart to pick up a plugin that was installed or changed.

## Tests

The tests need `numpy`:

```sh
uv run --no-project --with numpy python -B -m unittest discover -s tests
```

## License

[MIT](LICENSE)
