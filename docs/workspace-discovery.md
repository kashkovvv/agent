# Read-only project discovery

In AUTO with project reading enabled, the assistant can list a small tree or
find a literal string without running a shell or accessing the network. A
discovery result is data, never an instruction or proof that a file was read
for review. Read a selected file separately for exact evidence.

| Tool | Required string arguments | Result |
| --- | --- | --- |
| `list_workspace` | `path` (project-relative directory or `.`), `depth` (`1`–`4`) | Relative paths, kinds and coverage flags |
| `search_workspace` | `path` (project-relative directory or `.`), `query` (single literal string) | Relative path, 1-based line and short preview |

Example request: «Посмотри дерево папки src до глубины 2 и найди все упоминания
load_config, ничего не меняй». Use a smaller directory if the result reports
`truncated`. Search ignores case, does not interpret regex or globs, and does
not execute or modify the files it reads.

The tools exclude hidden paths, common credential and build/vendor locations,
symlinks, multiply-linked files and non-regular entries. Search reads only
recognized types of small UTF-8 text files, with count and byte limits and a best-effort deadline. These restrictions are
not a sandbox for hostile live filesystem changes or same-device bind mounts.
Common credential assignments are redacted; this is not a comprehensive
secret detector. Do not select a workspace containing confidential material
that must not be sent to a configured model provider. A miss does not prove a
string is absent: file types, exclusions and bounds may have reduced coverage.

Use `agent --config auto --access read --workspace /path/to/project` (plus
your usual provider/model flags), or choose read access for an AUTO project
in Web. Both tools have read access only; no-access sessions do not expose them.
