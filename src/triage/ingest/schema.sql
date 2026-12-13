-- Raw layer: one row per issue, the full GraphQL node kept as JSONB. Private data: never export.
CREATE TABLE IF NOT EXISTS raw_issues (
    repo        text        NOT NULL,
    number      integer     NOT NULL,
    node_id     text        NOT NULL,
    created_at  timestamptz NOT NULL,
    updated_at  timestamptz NOT NULL,
    payload     jsonb       NOT NULL,
    fetched_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (repo, number)
);
CREATE INDEX IF NOT EXISTS raw_issues_updated_idx ON raw_issues (repo, updated_at);

-- Incremental sync watermark: the latest updatedAt fully stored for a repo.
CREATE TABLE IF NOT EXISTS sync_state (
    repo          text        PRIMARY KEY,
    updated_since timestamptz NOT NULL,
    synced_at     timestamptz NOT NULL DEFAULT now()
);
