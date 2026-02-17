# Deploy Python API (Railway / Render)

## 1) Deploy Python API

### Render (khuyen nghi de thao tac)
- Tao `New Web Service` tu repo GitHub nay.
- Root Directory: `python-api`
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Sau khi deploy xong, lay URL, vi du: `https://finora-python-api.onrender.com`

### Railway
- Tao `New Project` -> `Deploy from GitHub repo`.
- Chon service trong folder `python-api` (Railway se doc `railway.json`).
- Sau khi deploy xong, lay URL public, vi du: `https://finora-python-api.up.railway.app`

## 2) Set env tren Vercel (frontend)

Trong Vercel project `nguyet-fin-engine`, them env:
- `NEXT_PUBLIC_PYTHON_API_URL=https://<python-api-url>`

Sau do redeploy production.

## 3) Set env tren Python API

Them env tren Render/Railway:
- `FRONTEND_ORIGIN=https://nguyet-fin-engine.vercel.app`

## 4) Kiem tra

- `https://<python-api-url>/health` phai tra `{"ok": true}`
- `https://nguyet-fin-engine.vercel.app/api/signal/VIC` khong con canh bao fallback
