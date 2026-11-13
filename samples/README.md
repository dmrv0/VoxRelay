# samples

Synthetic input for `docker compose up`: seven short two-channel tone recordings (8 kHz stereo
16-bit WAV, no speech) and their `manifest.json`, tenant `demo`, dated Monday 2027-03-01 to Wednesday 2027-03-03.

- `call_005.wav` is truncated on purpose (its header declares more audio than the file holds): the
  pipeline fails it once as `audio_truncated`.
- `call_007.wav` is byte-identical to `call_001.wav` and still its own call.

Regenerate them (deterministic): `python scripts/make_samples.py`.

## Your own recordings

Put the WAV files in one folder and describe them in a manifest whose `file` entries are
`recordings/<name>.wav`, relative to the manifest (same shape as `manifest.json` here: `tenants`,
then `recordings` with `id`, `tenant_id`, `file`, `language`, `channel`, `recorded_at` with a UTC
offset). The tenant must exist (`demo` and `acme` ship with the migrations). Then:

    MANIFEST_PATH=/path/to/manifest.json RECORDINGS_DIR=/path/to/wavs docker compose up

or set the two variables in `.env`. The CRM mock's calendar (2027-03-01 to 2027-03-19) can be
regenerated for other dates with `crm-mock/make_calendar.py`.
