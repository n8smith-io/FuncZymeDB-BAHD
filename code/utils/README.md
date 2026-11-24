# Shared utilities

| File | Use |
| --- | --- |
| `env.py` | Load optional settings from the repository's `.env` file. Exported environment variables take precedence. See [.env.example](../../.env.example). |
| `fasta_single_line.sh` | Convert multiline FASTA records to one sequence line per record. |
| `run_detached.sh` | Run a named command in a separate session with a log and PID file. Activate the analysis environment before launching it. |

```bash
code/utils/run_detached.sh figure5 python code/ml/rebuild_figure5.py
```
