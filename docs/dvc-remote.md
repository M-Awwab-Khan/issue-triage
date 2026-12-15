# DVC remotes

Two remotes, one default:

| Remote | Where | Use |
|---|---|---|
| `localstore` (default, set in `.dvc/config.local`, not committed) | a folder on the laptop | day-to-day work |
| `r2` (committed in `.dvc/config`, no credentials) | Cloudflare R2 bucket `issue-triage-dvc`, prefix `issue-triage` | Kaggle, Colab and any machine without the laptop folder |

## What is in the cloud, and what is not

Only the **cleaned layer** (`data/processed/issues.parquet` and `report.json`, the outputs of the `clean`
stage) is pushed. The raw export holds usernames and emails and training does not need it, so it stays on
the laptop. The bucket must stay **private** (no public `r2.dev` URL, no custom domain): the cleaned data
contains issue text, and AGENTS.md says the dataset is never published.

## Credentials

The R2 key pair lives only in `.env` (gitignored) or in the platform's secret store, under these names
(`.env.example` lists them without values):

```
R2_ACCOUNT_ID=
R2_ACCESS_KEY_ID=
R2_SECRET_ACCESS_KEY=
R2_BUCKET=
```

Use an R2 API token with Object Read & Write limited to this bucket. DVC reads `AWS_*` variable names, so
run dvc through the wrapper, which maps them for the child process only and never prints them:

```
python scripts/dvc_r2.py push -r r2 clean      # upload the cleaned layer
python scripts/dvc_r2.py pull -r r2 clean      # download it
python scripts/dvc_r2.py status -c -r r2       # what the remote has, compared with dvc.lock
```

## Kaggle or Colab

```
git clone https://github.com/M-Awwab-Khan/issue-triage.git && cd issue-triage
pip install -e . "dvc[s3]"
# add R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY as Kaggle secrets or Colab secrets, then export them:
#   os.environ["R2_ACCESS_KEY_ID"] = ...   (read from the secrets store, never typed into a notebook)
python scripts/dvc_r2.py pull -r r2 clean
```

After the pull, `data/processed/issues.parquet` has the md5 recorded in `dvc.lock`; DVC checks it.

## Verified

A fresh checkout with no `data/` directory pulled both files from R2 and the Parquet's md5 matched `dvc.lock`
(fb077d8721b1db4a1952a95969b7414f). The raw export is not in the bucket.

## Updating the data

After `dvc repro`, commit the new `dvc.lock`, then `python scripts/dvc_r2.py push -r r2 clean`. Push before
asking anyone (or any notebook) to pull the new lock, otherwise the pull cannot find the files.
