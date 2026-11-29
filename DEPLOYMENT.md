# Frontend deployment (Vercel static Vite site)

Vercel project settings:
- Framework preset: Vite (or Other)
- Root directory: `frontend`
- Build command: `npm run build` (Vercel installs dependencies; `npm ci && npm run build` is also valid)
- Output directory: `dist`
- No frontend environment variables are currently required for the static site.

The site is a Vite multi-page application. It builds static files into `frontend/dist`. Vercel supports the existing HTML entry points. If custom rewrites are needed, configure them in Vercel project settings or add a `vercel.json` after confirming routing behavior; avoid SPA fallback rewrites that would replace existing multi-page HTML routes.

## Current integration status
- Supabase project, schema and private `user-documents` bucket are provisioned.
- Backend Supabase client is configured through `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `SUPABASE_BUCKET_NAME`.
- No Supabase Auth UI/session flow is implemented yet.
- Existing document and analysis API endpoints still use local filesystem repositories and are unauthenticated.
- Do not expose backend AI credentials or Supabase secret/service-role keys in frontend environment variables.
- Do not upload personal documents to the current unauthenticated API on a public deployment. Implement and test authentication + ownership checks before enabling private per-user document storage.

## Backend deployment notes
- Backend root directory: `backend`
- Install: `pip install -r requirements.txt`
- ASGI application: `app.main:app`
- Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Set `ENVIRONMENT=production`, `DEBUG=false`, `LOG_LEVEL=INFO`, `AI_PROVIDER`, `AI_MODEL`, `AI_API_KEY`, `AI_BASE_URL`, `TESSERACT_EXECUTABLE`, `OCR_LANGUAGE`, `CORS_ORIGINS`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `SUPABASE_BUCKET_NAME` in the hosting provider's secret/environment settings.
- Configure CORS to the exact deployed frontend origin(s).
- Current local document storage is ephemeral on many hosting platforms; persistent storage or Supabase Storage integration is required before relying on uploaded files across restarts/deploys.
