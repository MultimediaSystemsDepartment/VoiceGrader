CREATE TABLE annotator_accounts (
    participant_key TEXT PRIMARY KEY,
    participant_id TEXT NOT NULL,
    password_iterations INTEGER NOT NULL,
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    session_id TEXT,
    session_password_fingerprint TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE UNIQUE INDEX idx_annotator_accounts_participant_id
    ON annotator_accounts(participant_id COLLATE NOCASE);

CREATE UNIQUE INDEX idx_annotator_accounts_session
    ON annotator_accounts(session_id)
    WHERE session_id IS NOT NULL;
