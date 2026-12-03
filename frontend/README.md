# NSE Stock Predictor – Frontend

Next.js dashboard that shows liquid NSE stocks, their 5-day forecasts,
the reasons behind each forecast, and the model's limitations.
It reads all data from the FastAPI backend in `../backend`.

## Run it

1. Start the backend (in `backend/`):
   ```
   venv\Scripts\activate
   uvicorn app.main:app --reload
   ```
2. Start the frontend (in `frontend/`):
   ```
   npm install
   npm run dev
   ```
3. Open http://localhost:3000

The backend address is set in `.env.local` (`API_URL`).

## Pages

| Address           | File                               | Shows                                    |
| ----------------- | ---------------------------------- | ---------------------------------------- |
| `/`               | `src/app/page.tsx`                 | All stocks, prices and 5-day signals     |
| `/stocks/SCOM`    | `src/app/stocks/[symbol]/page.tsx` | Forecast, chart, key drivers for a stock |
| `/model`          | `src/app/model/page.tsx`           | How forecasts are tested, limitations    |

## Folders

- `src/app/` – pages, plus `layout.tsx` (header, footer, disclaimer),
  `loading.tsx`, `error.tsx` and `not-found.tsx`
- `src/components/` – reusable pieces (forecast card, chart, badges)
- `src/lib/` – `types.ts` (data shapes), `api.ts` (backend calls),
  `format.ts` (number formatting)
