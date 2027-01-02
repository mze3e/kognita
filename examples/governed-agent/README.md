# governed-agent

Created by `kognita scaffold --template governed-agent`. The directory holds this
app and a SQLite policy and evidence store (`kognita.db`).

Install Kognos in the same Python environment before running the demo:

```bash
python -m pip install "kognos==0.2.1"
```

For the optional example import, use `"kognos[docling]==0.2.1"` instead.
From the scaffold directory:

```bash
python run_demo.py
```

The script runs four scenarios:

1. Allowed query. `dossier-agent` reads subject `2` (Tan Longitudinal Study). The decision and the retrieval are logged.
2. Denied query. The agent asks for subject `1` (Rivera Cohort). The call is denied with citations and nothing is retrieved.
3. Tampering. One evidence row is edited. `kognita evidence verify --db kognita.db` reports the break.
4. AI gateway. A prompt containing `ana@example.org` is sent through the gateway already in Kognita. A local stand-in stands in for the provider, so no provider key is required. The stand-in receives the redacted prompt. `MODEL_CALL` evidence stores the manifest hash, not the prompt.

The gateway call is made before the row is edited, so the manifest is on the chain that verify then reports as broken.

### Search with a local Kognos generation

Use a fresh scaffold and the matching Kognos version. The optional example
import requires its document extra. The following runs only the ordinary
search workflow, with the synthetic study and no provider.

```sh
python search.py import-example
python search.py build study.sqlite
python search.py query study.sqlite
```

The scaffold stores embedded knowledge items directly and uses Kognos for
ranking. The synthetic study import parses passages with Kognos and assigns
them the conservative C3 classification; production imports need their own
classification and access controls. Run the import once, or skip it to use
just the seeded rows. Build at a new path after any changes. Each query reopens the generation and uses the
ordinary broker. Keep the original store and reader for rollback.
