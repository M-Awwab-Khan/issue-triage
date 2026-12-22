# Test repository setup (Phase 6.4)

The service writes labels and one comment, and only to a repository you own. Godot is read-only.

## 1. Create the repository
1. On GitHub, create a new repository under your own account, for example `triage-sandbox`. It can be public or private; it needs Issues enabled (the default).
2. Do not add anything to it. The service creates the `topic:*` labels it needs on first use.

## 2. Create a fine-grained token (the development credential)
1. GitHub, Settings, Developer settings, Personal access tokens, Fine-grained tokens, Generate new token.
2. Resource owner: your account. Repository access: **Only select repositories**, and pick the test repository only.
3. Repository permissions: **Issues: Read and write** (labels and comments are issue permissions) and **Metadata: Read** (added automatically). Nothing else.
4. Expiration: 30 days or less.
5. Copy the token once into your local `.env` as `GITHUB_WRITE_TOKEN`. Do not paste it into the chat, a file under version control, or a log.

A token scoped to one repository cannot write to Godot even if the code were wrong. The code refuses as well (rule D2); the two guards are independent.

## 3. Configure
Add to `.env` (names only are in `.env.example`):

```
GITHUB_OWNER=<your login>
GITHUB_WRITE_REPOS=<your login>/triage-sandbox
GITHUB_WRITE_TOKEN=<the token from step 2>
WATCH_REPOS=<your login>/triage-sandbox
```

`GITHUB_TOKEN` stays the separate read-only token used to read Godot.

## 4. Later (the target credential)
A GitHub App installed on the test repository only, with Issues read and write, is the better long-term identity (short-lived installation tokens, no personal account). The writer takes a token string, so an App is added by minting an installation token in front of it; that is not built yet.
