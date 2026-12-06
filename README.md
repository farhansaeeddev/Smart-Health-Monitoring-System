# Smart Health Monitoring System (SHMS)

Beginner-friendly Flask + SQLite web app for tracking vitals, visualizing trends, and running basic ML risk predictions.

## Submission-friendly project structure

- `app.py`
- `models.py`
- `templates/`
- `static/`
- `ML/` (model training scripts / saved `.pkl` files)
- `requirements.txt`
- `vercel.json` & `.vercelignore`
- `README.md`
- `shms.db` (optional for local submission)

## Key features

- User auth + admin dashboard
- Add/edit/delete health records
- Blood pressure stored as `bp_systolic` and `bp_diastolic`
- Real BMI from stored `height_m`
- Dashboard risk badges + recommendations
- Plotly charts
- CSV/Excel import/export
- PDF report generation

## Datasets and ML proof (for viva/report)

You do **not** need to ship huge datasets in final submission. Typical proof:

1. Train models using dataset files.
2. Save trained `.pkl` model files.
3. Mention dataset sources in report.
4. Explain preprocessing + training workflow in viva.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open: `http://localhost:5000`

### Database notes (SQLite vs PostgreSQL)

- **Local runs (`python app.py`)**: uses `shms.db` in the project directory.
- **Vercel without `DATABASE_URL`**: falls back to `/tmp/shms.db` (ephemeral across cold starts).
- **Vercel with `DATABASE_URL`**: uses PostgreSQL via `pg8000` and auto-creates `users` and `health_records` tables plus the default `admin` account on startup.

## Notes

- This project is for educational use only, not medical diagnosis.
- Keep heavy folders out of submission (`venv`, `node_modules`, caches, datasets).
