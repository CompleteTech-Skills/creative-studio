# Continuity replay timelines

Replay timelines are not implemented in this checkout. The identity registry
in `scripts/continuity_registry.py` has no timeline creation, append, replay,
fork or merge API. The existing continuity contracts define event and snapshot
documents but do not evaluate them. The timeline work in issue #511 is a
prerequisite for the storage change described in issue #1049.

The identity registry currently limits the entire SQLite database to 256 MiB;
this is a shared database bound, not a demonstrated per-timeline capacity.
There is no measured practical event limit for replay in this checkout. The
4,096-event goal and linear growth under individual appends remain unverified.

After the timeline implementation is available, its maintainers need to store
incremental event content while preserving the original full-content SHA-256,
verify replay and snapshots for existing records, retain fork, merge and tamper
tests, and measure growth through 4,096 individual appends. Any practical limit
must be based on that implementation and measurement, including other registry
contents; the database size limit is not being raised here.
